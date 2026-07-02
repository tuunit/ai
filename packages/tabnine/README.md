# AI SDK - Tabnine Provider

The **[Tabnine provider](https://ai-sdk.dev/providers/ai-sdk-providers/tabnine)** for the [AI SDK](https://ai-sdk.dev/docs) contains language model support for Tabnine's OpenAI-compatible chat API.
Tabnine deployments can expose different upstream and on-prem model catalogs, so model IDs
and capabilities are deployment-specific and dynamic.

## Setup

The Tabnine provider is available in the `@ai-sdk/tabnine` module. You can install it with

```bash
npm i @ai-sdk/tabnine
```

## Provider Instance

You can import the default provider instance `tabnine` from `@ai-sdk/tabnine`:

```ts
import { tabnine } from '@ai-sdk/tabnine';

process.env.TABNINE_BASE_URL = 'https://your-tabnine-host/chat/openai/v1';
```

If your Tabnine deployment exposes a live model catalog, pass those models in through
`createTabnine({ modelRegistry })` or `setTabnineModelRegistry(...)` so reasoning and
other compatibility behavior can adapt per model.

## Example

```ts
import { tabnine } from '@ai-sdk/tabnine';
import { generateText } from 'ai';

const { text } = await generateText({
  model: tabnine('tabnine-protected-model'),
  prompt: 'Write a vegetarian lasagna recipe for 4 people.',
});
```

## Documentation

Please check out the **[Tabnine provider](https://ai-sdk.dev/providers/ai-sdk-providers/tabnine)** for more information.
