import { describe, expect, it, vi } from 'vitest';
import {
  __internal,
  createTabnine,
  type TabnineProviderSettings,
} from './tabnine-provider';
import type { TabnineModelRegistry } from './tabnine-chat-language-model-options';

function createJsonResponse(body: unknown) {
  return new Response(JSON.stringify(body), {
    headers: { 'content-type': 'application/json' },
  });
}

function createSseResponse(chunks: string[]) {
  const encoder = new TextEncoder();

  return new Response(
    new ReadableStream({
      start(controller) {
        for (const chunk of chunks) {
          controller.enqueue(encoder.encode(chunk));
        }

        controller.close();
      },
    }),
    {
      headers: { 'content-type': 'text/event-stream' },
    },
  );
}

function toSseChunk(payload: unknown) {
  return `data: ${JSON.stringify(payload)}\n\n`;
}

async function readStream(stream: ReadableStream<unknown>) {
  const reader = stream.getReader();
  const parts: unknown[] = [];

  while (true) {
    const { value, done } = await reader.read();

    if (done) {
      return parts;
    }

    parts.push(value);
  }
}

function createProvider(
  fetch: NonNullable<TabnineProviderSettings['fetch']>,
  settings: Omit<TabnineProviderSettings, 'fetch'> = {},
) {
  return createTabnine({
    apiKey: 'test-api-key',
    baseURL: 'https://tabnine.example.com/chat/openai/v1',
    fetch,
    ...settings,
  });
}

describe('tabnine provider', () => {
  it('injects reasoning config and strips tabnine-only fields from requests', async () => {
    const fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) =>
      createJsonResponse({
        id: 'chatcmpl-1',
        object: 'chat.completion',
        created: 1,
        model: 'tabnine-pro',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: 'ok',
            },
            finish_reason: 'stop',
          },
        ],
        usage: {
          prompt_tokens: 1,
          completion_tokens: 1,
          total_tokens: 2,
        },
      }),
    );

    const provider = createProvider(fetch);

    await provider('tabnine-pro').doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
      providerOptions: {
        tabnine: {
          capabilities: ['agent', 'gemini-thinking'],
          thinkingEnabled: true,
          thinkingMode: 'structured',
        },
      },
    });

    const [, init] = fetch.mock.calls[0] as [RequestInfo | URL, RequestInit];
    const body = JSON.parse(String(init.body)) as Record<string, unknown>;

    expect(body.thinking).toEqual({
      type: 'enabled',
      budget_tokens: 3000,
    });
    expect(body.tabnine).toBeUndefined();
    expect(body.capabilities).toBeUndefined();
    expect(body.thinkingEnabled).toBeUndefined();
    expect(body.thinkingMode).toBeUndefined();
  });

  it('infers thinking behavior from Tabnine capabilities', () => {
    const result = __internal.transformTabnineRequestPayload({
      model: 'tabnine-pro',
      messages: [
        {
          role: 'assistant',
          content: 'Visible answer',
          reasoning_content: 'Internal chain',
        },
      ],
      tabnine: {
        capabilities: ['agent', 'anthropic-thinking', 'thinking-tag'],
      },
    });

    expect(result.thinking).toEqual({
      type: 'enabled',
      budget_tokens: 3000,
    });
    expect((result.messages as Array<Record<string, unknown>>)[0]).toMatchObject({
      content: '<thinking>Internal chain</thinking>\nVisible answer',
    });
  });

  it('supports per-instance dynamic model registries', async () => {
    let registry: TabnineModelRegistry = {
      'local-model-v1': {
        capabilities: ['agent', 'anthropic-thinking'],
      },
    };

    const fetch = vi.fn(async (_input: RequestInfo | URL, init?: RequestInit) =>
      createJsonResponse({
        id: 'chatcmpl-1',
        object: 'chat.completion',
        created: 1,
        model: 'local-model-v2',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              content: 'ok',
            },
            finish_reason: 'stop',
          },
        ],
        usage: {
          prompt_tokens: 1,
          completion_tokens: 1,
          total_tokens: 2,
        },
      }),
    );

    const provider = createProvider(fetch, {
      modelRegistry: () => registry,
    });

    await provider('local-model-v1').doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
    });

    registry = {
      'local-model-v2': {
        capabilities: ['agent', 'thinking-tag', 'anthropic-thinking'],
      },
    };

    await provider('local-model-v2').doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'Hello again' }] }],
    });

    const [, firstInit] = fetch.mock.calls[0] as [RequestInfo | URL, RequestInit];
    const [, secondInit] = fetch.mock.calls[1] as [
      RequestInfo | URL,
      RequestInit,
    ];
    const firstBody = JSON.parse(String(firstInit.body)) as Record<string, unknown>;
    const secondBody = JSON.parse(String(secondInit.body)) as Record<string, unknown>;

    expect(firstBody.thinking).toEqual({
      type: 'enabled',
      budget_tokens: 3000,
    });
    expect(secondBody.thinking).toEqual({
      type: 'enabled',
      budget_tokens: 3000,
    });
  });

  it('maps stop finish reasons with tool calls to tool-calls', async () => {
    const fetch = vi.fn(async () =>
      createJsonResponse({
        id: 'chatcmpl-1',
        object: 'chat.completion',
        created: 1,
        model: 'tabnine-pro',
        choices: [
          {
            index: 0,
            message: {
              role: 'assistant',
              tool_calls: [
                {
                  id: 'call-1',
                  type: 'function',
                  function: {
                    name: 'weather',
                    arguments: '{}',
                  },
                },
              ],
            },
            finish_reason: 'stop',
          },
        ],
        usage: {
          prompt_tokens: 1,
          completion_tokens: 1,
          total_tokens: 2,
        },
      }),
    );

    const provider = createProvider(fetch);
    const result = await provider('tabnine-pro').doGenerate({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
    });

    expect(result.finishReason).toEqual({
      unified: 'tool-calls',
      raw: 'stop',
    });
  });

  it('maps streamed stop finish reasons with tool calls to tool-calls', async () => {
    const fetch = vi.fn(async () =>
      createSseResponse([
        toSseChunk({
          id: 'chatcmpl-1',
          object: 'chat.completion.chunk',
          created: 1,
          model: 'tabnine-pro',
          choices: [
            {
              index: 0,
              delta: {
                role: 'assistant',
                tool_calls: [
                  {
                    index: 0,
                    id: 'call-1',
                    type: 'function',
                    function: {
                      name: 'weather',
                      arguments: '{',
                    },
                  },
                ],
              },
              finish_reason: null,
            },
          ],
        }),
        toSseChunk({
          id: 'chatcmpl-1',
          object: 'chat.completion.chunk',
          created: 1,
          model: 'tabnine-pro',
          choices: [
            {
              index: 0,
              delta: {
                tool_calls: [
                  {
                    index: 0,
                    function: {
                      arguments: '}',
                    },
                  },
                ],
              },
              finish_reason: 'stop',
            },
          ],
        }),
        'data: [DONE]\n\n',
      ]),
    );

    const provider = createProvider(fetch);
    const result = await provider('tabnine-pro').doStream({
      prompt: [{ role: 'user', content: [{ type: 'text', text: 'Hello' }] }],
    });
    const parts = await readStream(result.stream);
    const finishPart = parts.find(
      part =>
        typeof part === 'object' &&
        part != null &&
        'type' in part &&
        part.type === 'finish',
    ) as { finishReason: { unified: string; raw: string | undefined } };

    expect(finishPart.finishReason).toEqual({
      unified: 'tool-calls',
      raw: 'stop',
    });
  });
});
