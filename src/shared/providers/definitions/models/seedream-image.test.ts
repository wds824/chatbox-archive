import type { ModelDependencies } from '../../../types/adapters'
import type { SentryScope } from '../../../utils/sentry_adapter'
import { describe, expect, it, vi } from 'vitest'
import CustomOpenAI from './custom-openai'
import CustomOpenAIResponses from './custom-openai-responses'
import { getSeedreamImageEndpoint, paintSeedreamImage, shouldUseSeedreamImageApi } from './seedream-image'

function createDependencies(): ModelDependencies {
  return {
    request: {
      apiRequest: vi.fn(),
      fetchWithOptions: vi.fn(),
    },
    storage: {
      saveImage: vi.fn(),
      getImage: vi.fn(),
    },
    sentry: {
      withScope: vi.fn((callback: (scope: SentryScope) => void) => callback({ setTag: vi.fn(), setExtra: vi.fn() })),
      captureException: vi.fn(),
    },
    getRemoteConfig: vi.fn(),
  }
}

describe('Seedream image API', () => {
  it('builds the TokenHub endpoint from base hosts with or without /v1', () => {
    expect(getSeedreamImageEndpoint('https://tokenhub.tencentmaas.com')).toBe(
      'https://tokenhub.tencentmaas.com/v1/wand/si-image/generation'
    )
    expect(getSeedreamImageEndpoint('https://tokenhub.tencentmaas.com/v1')).toBe(
      'https://tokenhub.tencentmaas.com/v1/wand/si-image/generation'
    )
    expect(getSeedreamImageEndpoint('https://tokenhub.tencentmaas.com/v1/wand/si-image/generation/')).toBe(
      'https://tokenhub.tencentmaas.com/v1/wand/si-image/generation'
    )
    expect(
      getSeedreamImageEndpoint('https://tokenhub.tencentmaas.com', '/v1/wand/si-image/generation')
    ).toBe('https://tokenhub.tencentmaas.com/v1/wand/si-image/generation')
  })

  it('supports endpoint-style model ids when the custom provider path is the Seedream endpoint', async () => {
    const dependencies = createDependencies()
    vi.mocked(dependencies.request.apiRequest).mockResolvedValue(
      new Response(JSON.stringify({ data: [{ b64_json: 'AQID', output_format: 'png' }] }), { status: 200 })
    )
    const instance = new CustomOpenAI(
      {
        apiKey: 'tokenhub-key',
        apiHost: 'https://tokenhub.tencentmaas.com/',
        apiPath: '/v1/wand/si-image/generation',
        model: { modelId: 'ep-o7hedgp8', type: 'image', apiStyle: 'openai' },
        useProxy: false,
      },
      dependencies
    )

    await expect(instance.paint({ prompt: 'cat', num: 1, aspectRatio: '16:9' })).resolves.toEqual([
      'data:image/png;base64,AQID',
    ])
    expect(dependencies.request.apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({
        url: 'https://tokenhub.tencentmaas.com/v1/wand/si-image/generation',
        body: expect.stringContaining('"model":"ep-o7hedgp8"'),
      })
    )
    const body = JSON.parse(String(vi.mocked(dependencies.request.apiRequest).mock.calls[0][0].body))
    expect(body).toMatchObject({ model: 'ep-o7hedgp8', prompt: 'cat', size: '2560x1440' })
  })

  it('sends the documented generation payload and returns a data URL', async () => {
    const request = vi.fn(async (_url: RequestInfo | URL, _init?: RequestInit) => {
      return new Response(
        JSON.stringify({
          data: [{ b64_json: 'iVBORw0KGgoAAAA', output_format: 'png', size: '2048x1152' }],
        }),
        { status: 200, headers: { 'content-type': 'application/json' } }
      )
    })
    const callback = vi.fn()
    const results = await paintSeedreamImage(
      {
        apiKey: 'tokenhub-key',
        apiHost: 'https://tokenhub.tencentmaas.com/v1',
        modelId: 'seedream-image-v5.5',
        fetch: request,
      },
      {
        prompt: 'a cat sitting on a windowsill at sunset',
        images: [{ imageUrl: 'https://example.com/reference.jpg' }],
        num: 1,
        aspectRatio: '16:9',
      },
      undefined,
      callback
    )

    expect(request).toHaveBeenCalledOnce()
    const [url, init] = request.mock.calls[0]
    expect(String(url)).toBe('https://tokenhub.tencentmaas.com/v1/wand/si-image/generation')
    expect(init?.method).toBe('POST')
    expect(init?.headers).toMatchObject({
      'Content-Type': 'application/json',
      Authorization: 'Bearer tokenhub-key',
    })
    expect(JSON.parse(String(init?.body))).toEqual({
      model: 'seedream-image-v5.5',
      prompt: 'a cat sitting on a windowsill at sunset',
      images: ['https://example.com/reference.jpg'],
      size: '2048x1152',
      response_format: 'b64_json',
      watermark: false,
    })
    expect(results).toEqual(['data:image/png;base64,iVBORw0KGgoAAAA'])
    expect(callback).toHaveBeenCalledWith('data:image/png;base64,iVBORw0KGgoAAAA')
  })

  it('uses lite pixel sizes, disables group mode, and loops for multiple images', async () => {
    let call = 0
    const request = vi.fn(async (_url: RequestInfo | URL, _init?: RequestInit) => {
      call += 1
      return new Response(
        JSON.stringify({ data: [{ b64_json: call === 1 ? 'aW1hZ2Ux' : 'aW1hZ2Uy', output_format: 'jpeg' }] }),
        { status: 200 }
      )
    })
    const results = await paintSeedreamImage(
      {
        apiKey: 'key',
        apiHost: 'https://tokenhub.tencentmaas.com/v1',
        modelId: 'tencent/seedream-image-v5.0-lite',
        fetch: request,
      },
      { prompt: 'two images', num: 2, aspectRatio: '1:1' }
    )

    expect(request).toHaveBeenCalledTimes(2)
    const body = JSON.parse(String(request.mock.calls[0][1]?.body))
    expect(body).toEqual({
      model: 'seedream-image-v5.0-lite',
      prompt: 'two images',
      size: '1920x1920',
      response_format: 'b64_json',
      watermark: false,
      sequential_image_generation: 'disabled',
    })
    expect(results).toEqual(['data:image/jpeg;base64,aW1hZ2Ux', 'data:image/jpeg;base64,aW1hZ2Uy'])
  })

  it('downloads URL results when the API does not return b64_json', async () => {
    const request = vi.fn(async (url: RequestInfo | URL) => {
      if (String(url).includes('example.com')) {
        return new Response(new Uint8Array([1, 2, 3]), {
          status: 200,
          headers: { 'content-type': 'image/png' },
        })
      }
      return new Response(JSON.stringify({ data: [{ url: 'https://example.com/result.png' }] }), {
        status: 200,
      })
    })

    const results = await paintSeedreamImage(
      {
        apiKey: 'key',
        apiHost: 'https://tokenhub.tencentmaas.com/v1',
        modelId: 'seedream-image-v5.0-pro',
        fetch: request,
      },
      { prompt: 'cat', num: 1 }
    )
    expect(results).toEqual(['data:image/png;base64,AQID'])
  })

  it('honors the per-model Seedream switch', async () => {
    expect(
      shouldUseSeedreamImageApi(
        { modelId: 'seedream-image-v5.5', useSeedreamApi: false },
        'https://tokenhub.tencentmaas.com/v1',
        '/v1/wand/si-image/generation'
      )
    ).toBe(false)
    expect(
      shouldUseSeedreamImageApi(
        { modelId: 'ep-o7hedgp8', useSeedreamApi: true },
        'https://example.test/v1',
        '/chat/completions'
      )
    ).toBe(true)

    const dependencies = createDependencies()
    vi.mocked(dependencies.request.apiRequest).mockResolvedValue(
      new Response(JSON.stringify({ data: [{ b64_json: 'AQID', output_format: 'png' }] }), { status: 200 })
    )
    const instance = new CustomOpenAI(
      {
        apiKey: 'key',
        apiHost: 'https://example.test/v1',
        apiPath: '/chat/completions',
        model: { modelId: 'any-image-id', type: 'image', apiStyle: 'openai', useSeedreamApi: true },
        useProxy: false,
      },
      dependencies
    )
    await expect(instance.paint({ prompt: 'cat', num: 1 })).resolves.toEqual(['data:image/png;base64,AQID'])
    expect(dependencies.request.apiRequest).toHaveBeenCalledWith(
      expect.objectContaining({ url: 'https://example.test/v1/wand/si-image/generation' })
    )
  })

  it('sends Seedream requests through custom OpenAI and Responses providers', async () => {
    for (const ProviderClass of [CustomOpenAI, CustomOpenAIResponses]) {
      const dependencies = createDependencies()
      vi.mocked(dependencies.request.apiRequest).mockResolvedValue(
        new Response(JSON.stringify({ data: [{ b64_json: 'AQID', output_format: 'png' }] }), { status: 200 })
      )
      const model = { modelId: 'seedream-image-v5.5', type: 'image' as const, apiStyle: 'openai' as const }
      const instance = new ProviderClass(
        {
          apiKey: 'tokenhub-key',
          apiHost: 'https://tokenhub.tencentmaas.com/v1',
          apiPath: ProviderClass === CustomOpenAIResponses ? '/responses' : '/chat/completions',
          model,
          useProxy: false,
        },
        dependencies
      )

      await expect(instance.paint({ prompt: 'cat', num: 1 })).resolves.toEqual(['data:image/png;base64,AQID'])
      expect(dependencies.request.apiRequest).toHaveBeenCalledWith(
        expect.objectContaining({
          url: 'https://tokenhub.tencentmaas.com/v1/wand/si-image/generation',
          method: 'POST',
          headers: expect.objectContaining({ Authorization: 'Bearer tokenhub-key' }),
        })
      )
    }
  })
})
