import type { ImageModelCapabilities } from '../../types/image-generation'

export type ImageModelFamily = 'gemini' | 'openai' | 'dall-e-2' | 'dall-e-3' | 'seedream' | 'seedream-lite'

type ImageSize = `${number}x${number}`

type ImageModelFamilyDefaults = {
  ratioOptions: string[]
  openaiSizes?: Partial<Record<string, ImageSize>>
}

const GPT_IMAGE_SIZES: Record<string, ImageSize> = {
  '1:1': '1024x1024',
  '3:2': '1536x1024',
  '2:3': '1024x1536',
}

const SEEDREAM_RATIOS = ['1:1', '3:2', '2:3', '4:3', '3:4', '16:9', '9:16', '4:5', '5:4', '21:9']

// Seedream v5.5 / v5.0 pro / flash: pixel size range 921600 - 4624220 total pixels.
const SEEDREAM_SIZES: Record<string, ImageSize> = {
  '1:1': '2048x2048',
  '3:2': '2048x1365',
  '2:3': '1365x2048',
  '4:3': '1920x1440',
  '3:4': '1440x1920',
  '16:9': '2048x1152',
  '9:16': '1152x2048',
  '4:5': '1600x2000',
  '5:4': '2000x1600',
  '21:9': '2016x864',
}

// Seedream v5.0 lite: pixel size range 3686400 - 16777216 total pixels.
const SEEDREAM_LITE_SIZES: Record<string, ImageSize> = {
  '1:1': '1920x1920',
  '3:2': '2352x1568',
  '2:3': '1568x2352',
  '4:3': '2220x1665',
  '3:4': '1665x2220',
  '16:9': '2560x1440',
  '9:16': '1440x2560',
  '4:5': '1720x2150',
  '5:4': '2150x1720',
  '21:9': '2940x1260',
}

const IMAGE_MODEL_CAPABILITIES: Record<ImageModelFamily | 'default', ImageModelFamilyDefaults> = {
  openai: {
    ratioOptions: ['auto', '1:1', '3:2', '2:3'],
    openaiSizes: GPT_IMAGE_SIZES,
  },
  'dall-e-2': {
    ratioOptions: ['auto', '1:1'],
    openaiSizes: { '1:1': '1024x1024' },
  },
  'dall-e-3': {
    ratioOptions: ['auto', '1:1', '7:4', '4:7'],
    openaiSizes: {
      '1:1': '1024x1024',
      '3:2': '1792x1024',
      '2:3': '1024x1792',
      '7:4': '1792x1024',
      '4:7': '1024x1792',
    },
  },
  gemini: {
    ratioOptions: ['auto', '1:1', '3:2', '2:3', '4:3', '3:4', '4:5', '5:4', '16:9', '9:16', '21:9'],
    openaiSizes: GPT_IMAGE_SIZES,
  },
  seedream: {
    ratioOptions: ['auto', ...SEEDREAM_RATIOS],
  },
  'seedream-lite': {
    ratioOptions: ['auto', ...SEEDREAM_RATIOS],
  },
  default: {
    ratioOptions: ['auto', '1:1', '3:2', '2:3'],
    openaiSizes: GPT_IMAGE_SIZES,
  },
}

export function isSeedreamImageModel(modelId: string): boolean {
  return /(?:^|\/)seedream-image-/i.test(modelId)
}

export function isSeedreamLiteImageModel(modelId: string): boolean {
  return isSeedreamImageModel(modelId) && /(?:^|[-_/])lite(?:[-_.]|$)/i.test(modelId)
}

export function getImageModelFamily(modelId: string): ImageModelFamily | 'default' {
  const normalizedModelId = modelId.toLowerCase()
  if (isSeedreamImageModel(normalizedModelId)) {
    return isSeedreamLiteImageModel(normalizedModelId) ? 'seedream-lite' : 'seedream'
  }
  if (normalizedModelId.includes('gemini') && normalizedModelId.includes('image')) return 'gemini'
  if (normalizedModelId.includes('dall-e-2')) return 'dall-e-2'
  if (normalizedModelId.includes('dall-e-3')) return 'dall-e-3'
  if (normalizedModelId.startsWith('gpt-image')) return 'openai'
  return 'default'
}

export function isGeminiImageModel(modelId: string): boolean {
  return getImageModelFamily(modelId) === 'gemini'
}

export function getRatioOptionsForModel(modelId: string): string[] {
  return IMAGE_MODEL_CAPABILITIES[getImageModelFamily(modelId)].ratioOptions
}

export function getOpenAIImageSizeForRatio(modelId: string, aspectRatio: string): ImageSize | undefined {
  return IMAGE_MODEL_CAPABILITIES[getImageModelFamily(modelId)].openaiSizes?.[aspectRatio]
}

export function getSeedreamImageSizeForRatio(modelId: string, aspectRatio: string | undefined): ImageSize | undefined {
  if (!aspectRatio || aspectRatio === 'auto') return undefined
  if (!isSeedreamImageModel(modelId)) {
    // Endpoint-style ids (e.g. ep-xxxx) point at an unknown Seedream variant. Use the
    // lite-range sizes, which are also valid for the standard models' pixel range.
    return SEEDREAM_LITE_SIZES[aspectRatio]
  }
  return (isSeedreamLiteImageModel(modelId) ? SEEDREAM_LITE_SIZES : SEEDREAM_SIZES)[aspectRatio]
}

export function getSeedreamImageCapabilities(modelId: string): ImageModelCapabilities | undefined {
  if (!isSeedreamImageModel(modelId)) return undefined
  return {
    aspectRatio: { values: [...SEEDREAM_RATIOS] },
    inputReferences: { min: 0, max: isSeedreamLiteImageModel(modelId) ? 14 : 10 },
  }
}

export function validateImageGenerationRequest(params: {
  modelId: string
  capabilities?: ImageModelCapabilities
  aspectRatio?: string
  referenceCount: number
}): void {
  const { modelId, capabilities, aspectRatio, referenceCount } = params
  if (!capabilities) return

  if (aspectRatio && aspectRatio !== 'auto') {
    if (!capabilities.aspectRatio) {
      throw new Error(`Image model ${modelId} does not support custom aspect ratios. Choose Auto.`)
    }
    const allowedRatios = capabilities.aspectRatio.values
    if (allowedRatios?.length && !allowedRatios.includes(aspectRatio)) {
      throw new Error(
        `Image model ${modelId} does not support aspect ratio ${aspectRatio}. Choose Auto or one of: ${allowedRatios.join(', ')}.`
      )
    }
  }

  if (!capabilities.inputReferences) {
    if (referenceCount > 0) {
      throw new Error(`Image model ${modelId} does not accept reference images. Remove the reference images.`)
    }
    return
  }

  const { min, max } = capabilities.inputReferences
  if (min !== undefined && referenceCount < min) {
    throw new Error(
      `Image model ${modelId} requires at least ${min} reference ${min === 1 ? 'image' : 'images'}. Upload more reference images.`
    )
  }
  if (max !== undefined && referenceCount > max) {
    throw new Error(
      `Image model ${modelId} accepts at most ${max} reference ${max === 1 ? 'image' : 'images'}. Remove some reference images.`
    )
  }
}
