import {
  createOpenAICompatible,
  type OpenAICompatibleProviderSettings,
} from '@ai-sdk/openai-compatible';
import {
  NoSuchModelError,
  type EmbeddingModelV4,
  type ImageModelV4,
  type LanguageModelV4,
  type LanguageModelV4Content,
  type LanguageModelV4FinishReason,
  type LanguageModelV4GenerateResult,
  type LanguageModelV4StreamPart,
  type LanguageModelV4StreamResult,
  type ProviderV4,
} from '@ai-sdk/provider';
import {
  loadApiKey,
  loadSetting,
  normalizeHeaders,
  parseJSON,
  safeParseJSON,
  withoutTrailingSlash,
  withUserAgentSuffix,
  type FetchFunction,
} from '@ai-sdk/provider-utils';
import { VERSION } from './version';
import type {
  TabnineModelConfig,
  TabnineModelRegistry,
  TabnineModelRegistrySource,
  TabnineThinkingMode,
} from './tabnine-chat-language-model-options';

const CHAT_COMPLETIONS_PATH = '/chat/completions';
const STREAM_CONTENT_TYPE = 'text/event-stream';
const JSON_CONTENT_TYPE = 'application/json';
const THINKING_BUDGET_TOKENS = 3000;
const TOOL_PART_TYPES = new Set([
  'tool-call',
  'tool-input-start',
  'tool-input-delta',
  'tool-input-end',
]);
const VALID_THINKING_MODES = new Set<TabnineThinkingMode>([
  'none',
  'structured',
  'tag',
]);

type MutableLanguageModelV4 = LanguageModelV4 & {
  doGenerate(
    options: Parameters<LanguageModelV4['doGenerate']>[0],
  ): Promise<LanguageModelV4GenerateResult>;
  doStream(
    options: Parameters<LanguageModelV4['doStream']>[0],
  ): Promise<LanguageModelV4StreamResult>;
};

type TabnineContext = {
  capabilities: string[];
  thinkingEnabled: boolean;
  thinkingMode: TabnineThinkingMode;
};

type TabnineRequestPayload = Record<string, unknown> & {
  model?: string;
  messages?: Array<Record<string, unknown>>;
  thinking?: unknown;
  tabnine?: unknown;
  capabilities?: unknown;
  thinkingEnabled?: unknown;
  thinkingMode?: unknown;
};

type TabnineTransformContext = {
  thoughtSignatureCache?: Map<string, string>;
  modelRegistry?: TabnineModelRegistry;
};

const DEFAULT_TABNINE_CONTEXT: TabnineContext = Object.freeze({
  capabilities: [],
  thinkingEnabled: false,
  thinkingMode: 'none',
});

const tabNineModelRegistry = new Map<string, TabnineContext>();

function hasThinkingRequestCapability(capabilities: string[]): boolean {
  return (
    capabilities.includes('gemini-thinking') ||
    capabilities.includes('anthropic-thinking')
  );
}

function inferThinkingMode(capabilities: string[]): TabnineThinkingMode {
  if (capabilities.includes('thinking-tag')) {
    return 'tag';
  }

  return hasThinkingRequestCapability(capabilities) ? 'structured' : 'none';
}

function isObject(value: unknown): value is Record<string, unknown> {
  return value != null && typeof value === 'object' && !Array.isArray(value);
}

function asObject(value: unknown): Record<string, unknown> | undefined {
  return isObject(value) ? value : undefined;
}

function cloneTabnineContext(
  context: TabnineContext = DEFAULT_TABNINE_CONTEXT,
): TabnineContext {
  return {
    capabilities: [...context.capabilities],
    thinkingEnabled: context.thinkingEnabled,
    thinkingMode: context.thinkingMode,
  };
}

function normalizeThinkingMode(value: unknown): TabnineThinkingMode {
  return VALID_THINKING_MODES.has(value as TabnineThinkingMode)
    ? (value as TabnineThinkingMode)
    : 'none';
}

function normalizeTabnineContext(value: unknown): TabnineContext {
  if (!isObject(value)) {
    return cloneTabnineContext();
  }

  const capabilities = Array.isArray(value.capabilities)
    ? value.capabilities.filter(
        (entry): entry is string => typeof entry === 'string',
      )
    : [];
  const inferredThinkingEnabled = hasThinkingRequestCapability(capabilities);
  const thinkingEnabled =
    value.thinkingEnabled === true ||
    value.thinking_enabled === true ||
    inferredThinkingEnabled;
  const inferredThinkingMode = inferThinkingMode(capabilities);

  return {
    capabilities,
    thinkingEnabled,
    thinkingMode: normalizeThinkingMode(
      value.thinkingMode ?? value.thinking_mode ?? inferredThinkingMode,
    ),
  };
}

function readInlineTabnineContext(payload: TabnineRequestPayload) {
  if (isObject(payload.tabnine)) {
    return normalizeTabnineContext(payload.tabnine);
  }

  if (
    Array.isArray(payload.capabilities) ||
    payload.thinkingEnabled === true ||
    typeof payload.thinkingMode === 'string'
  ) {
    return normalizeTabnineContext({
      capabilities: payload.capabilities,
      thinkingEnabled: payload.thinkingEnabled,
      thinkingMode: payload.thinkingMode,
    });
  }

  return undefined;
}

function getRegisteredTabnineContext(
  modelId: string,
  modelRegistry?: TabnineModelRegistry,
) {
  const localConfig = modelRegistry?.[modelId];

  if (localConfig != null) {
    return normalizeTabnineContext(localConfig);
  }

  const globalConfig = tabNineModelRegistry.get(modelId);
  return globalConfig != null ? cloneTabnineContext(globalConfig) : undefined;
}

function resolveTabnineContext(
  payload: TabnineRequestPayload,
  modelRegistry?: TabnineModelRegistry,
): TabnineContext {
  const inlineContext = readInlineTabnineContext(payload);

  if (inlineContext != null) {
    return inlineContext;
  }

  if (typeof payload.model === 'string' && payload.model.length > 0) {
    const registered = getRegisteredTabnineContext(payload.model, modelRegistry);
    if (registered != null) {
      return registered;
    }
  }

  return cloneTabnineContext();
}

function registerTabnineModel(identifier: string, model: TabnineModelConfig) {
  if (identifier.length === 0) {
    return;
  }

  tabNineModelRegistry.set(identifier, normalizeTabnineContext(model));
}

function extractAssistantTextContent(content: unknown): string {
  if (typeof content === 'string') {
    return content;
  }

  if (!Array.isArray(content)) {
    return '';
  }

  return content
    .map(part => {
      if (typeof part === 'string') {
        return part;
      }

      return part?.type === 'text' && typeof part.text === 'string'
        ? part.text
        : '';
    })
    .join('');
}

function extractReasoningMetadata(message: Record<string, unknown>) {
  const details = [
    message.reasoning_details,
    message.reasoningDetails,
    message.reasoning_metadata,
    message.reasoningMetadata,
  ].find(isObject);

  if (details == null) {
    return {};
  }

  return {
    signature:
      typeof details.signature === 'string' ? details.signature : undefined,
    redactedData:
      typeof details.redactedData === 'string'
        ? details.redactedData
        : typeof details.redacted_data === 'string'
          ? details.redacted_data
          : undefined,
  };
}

function stripAssistantReasoningFields(message: Record<string, unknown>) {
  const normalized = { ...message };

  delete normalized.reasoning_content;
  delete normalized.reasoning;
  delete normalized.reasoning_details;
  delete normalized.reasoningDetails;
  delete normalized.reasoning_metadata;
  delete normalized.reasoningMetadata;

  return normalized;
}

function serializeAssistantReasoningAsTag(
  message: Record<string, unknown>,
  reasoning: string,
) {
  const text = extractAssistantTextContent(message.content);
  const thinkingBlock = `<thinking>${reasoning}</thinking>`;

  return {
    ...stripAssistantReasoningFields(message),
    content: text.length > 0 ? `${thinkingBlock}\n${text}` : thinkingBlock,
  };
}

function serializeAssistantReasoningAsStructuredContent(
  message: Record<string, unknown>,
  reasoning: string,
) {
  const text = extractAssistantTextContent(message.content);
  const { signature, redactedData } = extractReasoningMetadata(message);

  return {
    ...stripAssistantReasoningFields(message),
    content: [
      {
        type: 'thinking',
        thinking: reasoning,
        ...(signature != null ? { signature } : {}),
      },
      ...(redactedData != null
        ? [{ type: 'redacted_thinking', data: redactedData }]
        : []),
      ...(text.length > 0 ? [{ type: 'text', text }] : []),
    ],
  };
}

function normalizeThoughtSignature(toolCall: unknown) {
  if (!isObject(toolCall)) {
    return toolCall;
  }

  const extraContent = asObject(toolCall.extra_content);
  const google = asObject(extraContent?.google);
  const functionObject = asObject(toolCall.function);
  const normalizedFunction = functionObject != null
    ? { ...functionObject }
    : toolCall.function;
  const thoughtSignature =
    google?.thought_signature ??
    (isObject(toolCall.function) ? toolCall.function.thought_signature : undefined);

  if (typeof thoughtSignature !== 'string' || thoughtSignature.length === 0) {
    return toolCall;
  }

  if (isObject(normalizedFunction)) {
    delete normalizedFunction.thought_signature;
  }

  return {
    ...toolCall,
    ...(normalizedFunction != null ? { function: normalizedFunction } : {}),
    extra_content: {
      ...(extraContent ?? {}),
      google: {
        ...(google ?? {}),
        thought_signature: thoughtSignature,
      },
    },
  };
}

function normalizeToolCalls(toolCalls: unknown) {
  if (!Array.isArray(toolCalls)) {
    return toolCalls;
  }

  return toolCalls.map(normalizeThoughtSignature);
}

function recordThoughtSignaturesFromToolCalls(
  toolCalls: unknown,
  cache: Map<string, string>,
) {
  if (!Array.isArray(toolCalls)) {
    return;
  }

  for (const toolCall of toolCalls.map(normalizeThoughtSignature)) {
    if (!isObject(toolCall)) {
      continue;
    }

    const toolCallId = toolCall.id;
    const thoughtSignature = asObject(asObject(toolCall.extra_content)?.google)
      ?.thought_signature;

    if (
      typeof toolCallId === 'string' &&
      toolCallId.length > 0 &&
      typeof thoughtSignature === 'string' &&
      thoughtSignature.length > 0
    ) {
      cache.set(toolCallId, thoughtSignature);
    }
  }
}

function recordThoughtSignatures(payload: unknown, cache: Map<string, string>) {
  if (!isObject(payload) || !Array.isArray(payload.choices)) {
    return;
  }

  for (const choice of payload.choices) {
    if (!isObject(choice)) {
      continue;
    }

    recordThoughtSignaturesFromToolCalls(
      asObject(choice.message)?.tool_calls,
      cache,
    );
    recordThoughtSignaturesFromToolCalls(asObject(choice.delta)?.tool_calls, cache);
  }
}

function injectThoughtSignaturesIntoMessages(
  messages: unknown,
  cache: Map<string, string>,
) {
  if (!Array.isArray(messages)) {
    return messages;
  }

  return messages.map(message => {
    if (!isObject(message) || message.role !== 'assistant') {
      return message;
    }

    if (!Array.isArray(message.tool_calls)) {
      return message;
    }

    let changed = false;

    const toolCalls = message.tool_calls.map(toolCall => {
      if (!isObject(toolCall)) {
        return toolCall;
      }

      const toolCallId = toolCall.id;
      const extraContent = asObject(toolCall.extra_content);
      const google = asObject(extraContent?.google);
      const existingSignature = google?.thought_signature;

      if (
        typeof toolCallId !== 'string' ||
        toolCallId.length === 0 ||
        (typeof existingSignature === 'string' && existingSignature.length > 0)
      ) {
        return toolCall;
      }

      const cachedSignature = cache.get(toolCallId);
      if (typeof cachedSignature !== 'string' || cachedSignature.length === 0) {
        return toolCall;
      }

      changed = true;

      return {
        ...toolCall,
        function: {
          ...(isObject(toolCall.function) ? toolCall.function : {}),
          thought_signature: cachedSignature,
        },
        extra_content: {
          ...(extraContent ?? {}),
          google: {
            ...(google ?? {}),
            thought_signature: cachedSignature,
          },
        },
      };
    });

    return changed ? { ...message, tool_calls: toolCalls } : message;
  });
}

function serializeAssistantReasoning(
  messages: unknown,
  thinkingMode: TabnineThinkingMode,
) {
  if (!Array.isArray(messages) || thinkingMode === 'none') {
    return { messages, changed: false };
  }

  let changed = false;

  const normalizedMessages = messages.map(message => {
    if (!isObject(message) || message.role !== 'assistant') {
      return message;
    }

    const reasoning =
      typeof message.reasoning_content === 'string' &&
      message.reasoning_content.length > 0
        ? message.reasoning_content
        : typeof message.reasoning === 'string' && message.reasoning.length > 0
          ? message.reasoning
          : '';

    if (reasoning.length === 0) {
      return message;
    }

    changed = true;

    return thinkingMode === 'tag'
      ? serializeAssistantReasoningAsTag(message, reasoning)
      : serializeAssistantReasoningAsStructuredContent(message, reasoning);
  });

  return { messages: normalizedMessages, changed };
}

function insertSyntheticAssistantMessages(messages: unknown) {
  if (!Array.isArray(messages)) {
    return { messages, inserted: false };
  }

  const normalizedMessages: unknown[] = [];
  let inserted = false;

  for (let index = 0; index < messages.length; index += 1) {
    const message = messages[index];
    const nextMessage = messages[index + 1];

    normalizedMessages.push(message);

    if (
      isObject(message) &&
      message.role === 'tool' &&
      isObject(nextMessage) &&
      nextMessage.role === 'user'
    ) {
      normalizedMessages.push({ role: 'assistant', content: '.' });
      inserted = true;
    }
  }

  return { messages: normalizedMessages, inserted };
}

function stripTabninePrivateFields(payload: TabnineRequestPayload) {
  const normalized = { ...payload };

  delete normalized.tabnine;
  delete normalized.capabilities;
  delete normalized.thinkingEnabled;
  delete normalized.thinkingMode;

  return normalized;
}

function transformTabnineRequestPayload(
  payload: Record<string, unknown>,
  context: TabnineTransformContext = {},
) {
  if (!isObject(payload) || !Array.isArray(payload.messages)) {
    return payload;
  }

  const thoughtSignatureCache =
    context.thoughtSignatureCache instanceof Map
      ? context.thoughtSignatureCache
      : new Map<string, string>();
  const tabNineContext = resolveTabnineContext(payload, context.modelRegistry);

  let normalizedPayload: TabnineRequestPayload = {
    ...stripTabninePrivateFields(payload),
    messages: injectThoughtSignaturesIntoMessages(
      payload.messages,
      thoughtSignatureCache,
    ) as Array<Record<string, unknown>>,
  };

  if (
    tabNineContext.thinkingEnabled &&
    normalizedPayload.thinking === undefined
  ) {
    normalizedPayload = {
      ...normalizedPayload,
      thinking: {
        type: 'enabled',
        budget_tokens: THINKING_BUDGET_TOKENS,
      },
    };
  }

  const serializedReasoning = serializeAssistantReasoning(
    normalizedPayload.messages,
    tabNineContext.thinkingMode,
  );
  const normalizedTransitions = insertSyntheticAssistantMessages(
    serializedReasoning.messages,
  );

  return {
    ...normalizedPayload,
    messages: normalizedTransitions.messages as Array<Record<string, unknown>>,
  };
}

function extractThinkingDelta(contentBlocks: unknown): string | undefined {
  if (!Array.isArray(contentBlocks)) {
    return undefined;
  }

  const thinking = contentBlocks.flatMap(block => {
    const delta = asObject(asObject(block)?.delta);

    return typeof delta?.thinking === 'string' && delta.thinking.length > 0
      ? [delta.thinking]
      : [];
  });

  return thinking.length > 0 ? thinking.join('') : undefined;
}

function extractTextDelta(contentBlocks: unknown): string | undefined {
  if (!Array.isArray(contentBlocks)) {
    return undefined;
  }

  const text = contentBlocks.flatMap(block => {
    const delta = asObject(asObject(block)?.delta);

    return typeof delta?.text === 'string' && delta.text.length > 0
      ? [delta.text]
      : [];
  });

  return text.length > 0 ? text.join('') : undefined;
}

function normalizeDelta(delta: unknown) {
  if (!isObject(delta)) {
    return delta;
  }

  const reasoning = extractThinkingDelta(delta.content_blocks);
  const text = extractTextDelta(delta.content_blocks);

  return {
    ...delta,
    ...(delta.tool_calls != null
      ? { tool_calls: normalizeToolCalls(delta.tool_calls) }
      : {}),
    ...(text != null && delta.content == null ? { content: text } : {}),
    ...(reasoning != null && delta.reasoning_content == null
      ? { reasoning_content: reasoning }
      : {}),
  };
}

function normalizeMessage(message: unknown) {
  if (!isObject(message)) {
    return message;
  }

  const reasoning = extractThinkingDelta(message.content_blocks);
  const text = extractTextDelta(message.content_blocks);

  return {
    ...message,
    ...(message.tool_calls != null
      ? { tool_calls: normalizeToolCalls(message.tool_calls) }
      : {}),
    ...(text != null && message.content == null ? { content: text } : {}),
    ...(reasoning != null && message.reasoning_content == null
      ? { reasoning_content: reasoning }
      : {}),
  };
}

function normalizeChoice(choice: unknown) {
  if (!isObject(choice)) {
    return choice;
  }

  return {
    ...choice,
    finish_reason:
      typeof choice.finish_reason === 'string'
        ? choice.finish_reason.toLowerCase()
        : choice.finish_reason,
    ...(choice.delta != null ? { delta: normalizeDelta(choice.delta) } : {}),
    ...(choice.message != null
      ? { message: normalizeMessage(choice.message) }
      : {}),
  };
}

function normalizeOpenAICompatiblePayload(payload: unknown) {
  if (!isObject(payload) || !Array.isArray(payload.choices)) {
    return payload;
  }

  return {
    ...payload,
    choices: payload.choices.map(normalizeChoice),
  };
}

function splitSseBuffer(buffer: string) {
  const blocks = buffer.split('\n\n');
  const trailing = buffer.endsWith('\n\n') ? '' : (blocks.pop() ?? '');
  return { blocks, trailing };
}

function cloneResponseWithBody(response: Response, body: BodyInit | null) {
  return new Response(body, {
    status: response.status,
    statusText: response.statusText,
    headers: response.headers,
  });
}

async function normalizeSseDataLine(
  line: string,
  cache: Map<string, string>,
): Promise<string> {
  if (!line.startsWith('data:')) {
    return line;
  }

  const data = line.slice(5).trim();

  if (data.length === 0 || data === '[DONE]') {
    return line;
  }

  const parsed = await safeParseJSON({ text: data });
  if (!parsed.success) {
    return line;
  }

  recordThoughtSignatures(parsed.value, cache);
  return `data: ${JSON.stringify(normalizeOpenAICompatiblePayload(parsed.value))}`;
}

async function normalizeSseBlocks(
  blocks: string[],
  cache: Map<string, string>,
) {
  const normalizedBlocks = await Promise.all(
    blocks.map(async block => {
      const lines = await Promise.all(
        block.split('\n').map(line => normalizeSseDataLine(line, cache)),
      );

      return lines.join('\n');
    }),
  );

  return normalizedBlocks.join('\n\n');
}

async function flushSseBuffer(buffer: string, cache: Map<string, string>) {
  const { blocks, trailing } = splitSseBuffer(buffer);
  const text =
    blocks.length > 0 ? `${await normalizeSseBlocks(blocks, cache)}\n\n` : '';

  return { text, trailing };
}

function normalizeSseResponse(response: Response, cache: Map<string, string>) {
  if (response.body == null) {
    return response;
  }

  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const encoder = new TextEncoder();
  let buffer = '';

  const body = new ReadableStream<Uint8Array>({
    async pull(controller) {
      while (true) {
        const { value, done } = await reader.read();

        if (done) {
          if (buffer.length > 0) {
            const { text } = await flushSseBuffer(`${buffer}\n\n`, cache);

            if (text.length > 0) {
              controller.enqueue(encoder.encode(text));
            }
          }

          controller.close();
          return;
        }

        buffer += decoder.decode(value, { stream: true });
        const { text, trailing } = await flushSseBuffer(buffer, cache);
        buffer = trailing;

        if (text.length > 0) {
          controller.enqueue(encoder.encode(text));
          return;
        }
      }
    },
  });

  return cloneResponseWithBody(response, body);
}

async function normalizeJsonResponse(
  response: Response,
  cache: Map<string, string>,
) {
  const text = await response.text();
  const payload = await parseJSON({ text });

  recordThoughtSignatures(payload, cache);

  return cloneResponseWithBody(
    response,
    JSON.stringify(normalizeOpenAICompatiblePayload(payload)),
  );
}

function isChatCompletionsRequest(input: Parameters<FetchFunction>[0]) {
  const url =
    typeof input === 'string'
      ? input
      : input instanceof URL
        ? input.toString()
        : input.url;

  return url.includes(CHAT_COMPLETIONS_PATH);
}

function createNormalizedFetch(baseFetch: FetchFunction, cache: Map<string, string>) {
  return async function normalizedFetch(
    input: Parameters<FetchFunction>[0],
    init?: Parameters<FetchFunction>[1],
  ) {
    const response = await baseFetch(input, init);

    if (!isChatCompletionsRequest(input)) {
      return response;
    }

    const contentType = response.headers.get('content-type') ?? '';

    if (contentType.includes(STREAM_CONTENT_TYPE)) {
      return normalizeSseResponse(response, cache);
    }

    if (contentType.includes(JSON_CONTENT_TYPE)) {
      return normalizeJsonResponse(response, cache);
    }

    return response;
  };
}

function createTabnineFetch(
  baseFetch: FetchFunction,
  cache: Map<string, string>,
  settings: Pick<TabnineProviderSettings, 'apiKey'>,
) {
  const normalizedFetch = createNormalizedFetch(baseFetch, cache);

  return async function tabNineFetch(
    input: Parameters<FetchFunction>[0],
    init?: Parameters<FetchFunction>[1],
  ) {
    const headers = withUserAgentSuffix(
      {
        ...normalizeHeaders(init?.headers),
        authorization: `Bearer ${loadApiKey({
          apiKey: settings.apiKey,
          environmentVariableName: 'TABNINE_API_KEY',
          description: 'Tabnine',
        })}`,
      },
      `ai-sdk/tabnine/${VERSION}`,
    );

    return normalizedFetch(input, {
      ...init,
      headers,
    });
  };
}

function resolveModelRegistry(
  source: TabnineModelRegistrySource | undefined,
): TabnineModelRegistry | undefined {
  return typeof source === 'function' ? source() : source;
}

function hasToolCallsInContent(content: LanguageModelV4Content[]) {
  return content.some(part => part.type === 'tool-call');
}

function hasToolParts(part: LanguageModelV4StreamPart) {
  return TOOL_PART_TYPES.has(part.type) || part.type === 'tool-call';
}

function withToolCallFinishReason(
  finishReason: LanguageModelV4FinishReason,
  hasToolCalls: boolean,
): LanguageModelV4FinishReason {
  return hasToolCalls && finishReason.unified === 'stop'
    ? { ...finishReason, unified: 'tool-calls' }
    : finishReason;
}

function wrapGenerateResult(result: LanguageModelV4GenerateResult) {
  return {
    ...result,
    finishReason: withToolCallFinishReason(
      result.finishReason,
      hasToolCallsInContent(result.content),
    ),
  };
}

function wrapStreamResult(result: LanguageModelV4StreamResult) {
  let hasToolCalls = false;

  return {
    ...result,
    stream: result.stream.pipeThrough(
      new TransformStream<LanguageModelV4StreamPart, LanguageModelV4StreamPart>({
        transform(part, controller) {
          if (hasToolParts(part)) {
            hasToolCalls = true;
          }

          if (part.type === 'finish') {
            controller.enqueue({
              ...part,
              finishReason: withToolCallFinishReason(
                part.finishReason,
                hasToolCalls,
              ),
            });
            return;
          }

          controller.enqueue(part);
        },
      }),
    ),
  };
}

function wrapLanguageModel(model: LanguageModelV4) {
  const mutableModel = model as MutableLanguageModelV4;
  const originalDoGenerate = mutableModel.doGenerate.bind(mutableModel);
  const originalDoStream = mutableModel.doStream.bind(mutableModel);

  mutableModel.doGenerate = async function doGenerate(options) {
    return wrapGenerateResult(await originalDoGenerate(options));
  };

  mutableModel.doStream = async function doStream(options) {
    return wrapStreamResult(await originalDoStream(options));
  };

  return mutableModel;
}

function wrapModelFactory(factory: (modelId: string) => LanguageModelV4) {
  return (modelId: string) => wrapLanguageModel(factory(modelId));
}

export interface TabnineProvider extends ProviderV4 {
  (modelId: string): LanguageModelV4;

  /**
   * Creates a Tabnine chat model for text generation.
   */
  languageModel(modelId: string): LanguageModelV4;

  /**
   * Creates a Tabnine chat model for text generation.
   */
  chat(modelId: string): LanguageModelV4;

  /**
   * Creates a Tabnine chat model for text generation.
   */
  chatModel(modelId: string): LanguageModelV4;
}

export interface TabnineProviderSettings {
  /**
   * Base URL for the Tabnine OpenAI-compatible API.
   * There is no default host. Pass it explicitly or use the
   * `TABNINE_BASE_URL` environment variable.
   */
  baseURL?: string;

  /**
   * API key sent as the bearer token in the `Authorization` header.
   * Defaults to the `TABNINE_API_KEY` environment variable.
   */
  apiKey?: string;

  /**
   * Custom headers to include in requests.
   */
  headers?: Record<string, string>;

  /**
   * Custom fetch implementation.
   */
  fetch?: FetchFunction;

  /**
   * Include usage information in streaming responses.
   */
  includeUsage?: boolean;

  /**
   * Whether the provider supports structured outputs.
   */
  supportsStructuredOutputs?: boolean;

  /**
   * Optional request transformer applied before the Tabnine normalization layer.
   */
  transformRequestBody?: OpenAICompatibleProviderSettings['transformRequestBody'];

  /**
   * Optional dynamic model registry for the current Tabnine deployment.
   * Use this to attach live model metadata discovered at runtime.
   */
  modelRegistry?: TabnineModelRegistrySource;
}

export function setTabnineModelRegistry(models: TabnineModelRegistry) {
  tabNineModelRegistry.clear();

  for (const [slug, model] of Object.entries(models)) {
    registerTabnineModel(slug, model);

    if (typeof model.id === 'string' && model.id.length > 0) {
      registerTabnineModel(model.id, model);
    }
  }
}

export function clearTabnineModelRegistry() {
  tabNineModelRegistry.clear();
}

export function createTabnine(
  options: TabnineProviderSettings = {},
): TabnineProvider {
  const thoughtSignaturesByToolCallId = new Map<string, string>();
  const getModelRegistry = () => resolveModelRegistry(options.modelRegistry);
  const createBaseProvider = () =>
    createOpenAICompatible({
      baseURL: withoutTrailingSlash(
        loadSetting({
          settingValue: options.baseURL,
          environmentVariableName: 'TABNINE_BASE_URL',
          settingName: 'baseURL',
          description: 'Tabnine base URL',
        }),
      )!,
      name: 'tabnine',
      headers: {
        'cloud-sla': 'onprem',
        ...options.headers,
      },
      includeUsage: options.includeUsage,
      supportsStructuredOutputs: options.supportsStructuredOutputs,
      fetch: createTabnineFetch(
        options.fetch ?? globalThis.fetch,
        thoughtSignaturesByToolCallId,
        options,
      ),
      transformRequestBody: args =>
        transformTabnineRequestPayload(
          options.transformRequestBody?.(args) ?? args,
          {
            modelRegistry: getModelRegistry(),
            thoughtSignatureCache: thoughtSignaturesByToolCallId,
          },
        ),
    });

  const createChatModel = (modelId: string) =>
    wrapLanguageModel(createBaseProvider().languageModel(modelId));

  return Object.assign(
    function provider(modelId: string) {
      if (new.target) {
        throw new Error(
          'The Tabnine model function cannot be called with the new keyword.',
        );
      }

      return createChatModel(modelId);
    },
    {
      specificationVersion: 'v4' as const,
      languageModel: createChatModel,
      chat: createChatModel,
      chatModel: createChatModel,
      embeddingModel(modelId: string): EmbeddingModelV4 {
        throw new NoSuchModelError({ modelId, modelType: 'embeddingModel' });
      },
      imageModel(modelId: string): ImageModelV4 {
        throw new NoSuchModelError({ modelId, modelType: 'imageModel' });
      },
    },
  ) as TabnineProvider;
}

export const tabnine = createTabnine();

export const __internal = {
  clearTabnineModelRegistry,
  normalizeOpenAICompatiblePayload,
  setTabnineModelRegistry,
  transformTabnineRequestPayload,
};
