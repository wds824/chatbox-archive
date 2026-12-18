import { ApiError } from '../../../models/errors'
import {
  getSeedreamImageSizeForRatio,
  isSeedreamImageModel,
  isSeedreamLiteImageModel,
} from '../image-models'

export interface SeedreamImagePaintParams {
  prompt: string
  images?: { imageUrl: string }[]
  num: number
  aspectRatio?: string
}

export interface SeedreamImagePaintOptions {
  apiKey: string
  apiHost: string
  apiPath?: string
  modelId: string
  fetch: typeof globalThis.fetch
  headers?: Record<string, string>
}

type SeedreamImageResponseItem = {
  b64_json?: string
  url?: string
  output_format?: string
}

type SeedreamImageResponse = {
  data?: SeedreamImageResponseItem[]
  error?: { message?: string }
  message?: string
}

const SEEDREAM_IMAGE_PATH = '/wand/si-image/generation'

export function shouldUseSeedreamImageApi(
  model: { modelId: string; useSeedreamApi?: boolean },
  apiHost?: string,
  apiPath?: string
): boolean {
  if (model.useSeedreamApi === false) return false
  if (model.useSeedreamApi === true) return true
  return isSeedreamImageModel(model.modelId) || isSeedreamImageEndpoint(apiHost, apiPath)
}

export function isSeedreamImageEndpoint(apiHost: string | undefined, apiPath?: string): boolean {
  return (
    Boolean(apiHost?.includes('tokenhub.tencentmaas.com')) ||
    Boolean(apiHost?.includes(SEEDREAM_IMAGE_PATH)) ||
    Boolean(apiPath?.includes(SEEDREAM_IMAGE_PATH))
  )
}

export function getSeedreamImageEndpoint(apiHost: string, apiPath?: string): string {
  const trimmed = apiHost.trim().replace(/\/+$/, '')
  const trimmedPath = apiPath?.trim()
  if (trimmedPath?.includes(SEEDREAM_IMAGE_PATH)) {
    const rest = trimmedPath.slice(trimmedPath.indexOf(SEEDREAM_IMAGE_PATH))
    if (trimmed.endsWith('/v1')) return `${trimmed}${rest}`
    return `${trimmed}/v1${rest}`
  }
  if (trimmed.endsWith(SEEDREAM_IMAGE_PATH)) return trimmed
  if (trimmed.endsWith('/v1')) return `${trimmed}${SEEDREAM_IMAGE_PATH}`
  return `${trimmed}/v1${SEEDREAM_IMAGE_PATH}`
}

function getSeedreamRequestModelId(modelId: string): string {
  const separator = modelId.lastIndexOf('/')
  return separator >= 0 ? modelId.slice(separator + 1) : modelId
}

function mediaTypeFromFormat(format: string | undefined, base64: string): string {
  const normalized = format?.toLowerCase()
  if (normalized === 'png') return 'image/png'
  if (normalized === 'jpeg' || normalized === 'jpg') return 'image/jpeg'
  if (normalized === 'webp') return 'image/webp'
  if (base64.startsWith('iVBORw0KGgo')) return 'image/png'
  if (base64.startsWith('/9j/')) return 'image/jpeg'
  if (base64.startsWith('UklGR')) return 'image/webp'
  return 'image/jpeg'
}

function arrayBufferToBase64(buffer: ArrayBuffer): string {
  const bytes = new Uint8Array(buffer)
  let binary = ''
  const chunkSize = 0x8000
  for (let offset = 0; offset < bytes.length; offset += chunkSize) {
    binary += String.fromCharCode(...bytes.subarray(offset, offset + chunkSize))
  }
  return btoa(binary)
}

function getErrorMessage(payload: SeedreamImageResponse, fallback: string): string {
  return payload.error?.message || payload.message || fallback
}

export async function paintSeedreamImage(
  options: SeedreamImagePaintOptions,
  params: SeedreamImagePaintParams,
  signal?: AbortSignal,
  callback?: (picBase64: string) => void | Promise<void>
): Promise<string[]> {
  const endpoint = getSeedreamImageEndpoint(options.apiHost, options.apiPath)
  const model = getSeedreamRequestModelId(options.modelId)
  const images = params.images?.map((image) => image.imageUrl).filter((url) => url.trim().length > 0)
  const size = getSeedreamImageSizeForRatio(options.modelId, params.aspectRatio)
  const isLite = isSeedreamLiteImageModel(options.modelId)
  const count = Math.max(1, Math.floor(params.num || 1))
  const dataUrls: string[] = []

  for (let index = 0; index < count; index++) {
    const body: Record<string, unknown> = {
      model,
      prompt: params.prompt,
      response_format: 'b64_json',
      watermark: false,
    }
    if (images?.length) body.images = images
    if (size) body.size = size
    if (isLite) body.sequential_image_generation = 'disabled'

    const response = await options.fetch(endpoint, {
      method: 'POST',
      headers: {
        'Content-Type': 'application/json',
        Authorization: `Bearer ${options.apiKey}`,
        ...(options.headers ?? {}),
      },
      body: JSON.stringify(body),
      signal,
    })
    const responseText = await response.text()
    if (!response.ok) {
      let payload: SeedreamImageResponse = {}
      try {
        payload = JSON.parse(responseText) as SeedreamImageResponse
      } catch {
        // Keep the raw text as the fallback error message.
      }
      throw new ApiError(
        getErrorMessage(payload, `Seedream image generation failed with status ${response.status}`),
        responseText,
        response.status
      )
    }

    let payload: SeedreamImageResponse
    try {
      payload = JSON.parse(responseText) as SeedreamImageResponse
    } catch {
      throw new ApiError('Invalid response from Seedream API', responseText, response.status)
    }
    const items = payload.data ?? []
    if (items.length === 0) {
      throw new ApiError(getErrorMessage(payload, 'Seedream API returned no images'), responseText, response.status)
    }

    for (const item of items) {
      let dataUrl: string | undefined
      if (item.b64_json) {
        const mediaType = mediaTypeFromFormat(item.output_format, item.b64_json)
        dataUrl = item.b64_json.startsWith('data:')
          ? item.b64_json
          : `data:${mediaType};base64,${item.b64_json}`
      } else if (item.url) {
        const imageResponse = await options.fetch(item.url, { method: 'GET', signal })
        if (!imageResponse.ok) {
          throw new ApiError(
            `Failed to download Seedream image (${imageResponse.status})`,
            undefined,
            imageResponse.status
          )
        }
        const mediaType = imageResponse.headers.get('content-type') || mediaTypeFromFormat(item.output_format, '')
        dataUrl = `data:${mediaType};base64,${arrayBufferToBase64(await imageResponse.arrayBuffer())}`
      }
      if (dataUrl) {
        await callback?.(dataUrl)
        dataUrls.push(dataUrl)
      }
    }

    if (dataUrls.length >= count) break
  }

  return dataUrls
}
