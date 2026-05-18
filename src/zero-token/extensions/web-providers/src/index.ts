import { definePluginEntry } from "openclaw/plugin-sdk/plugin-entry";
import { buildDeepseekWebProvider, buildClaudeWebProvider, buildChatGPTWebProvider } from "../../bridge/web-providers.js";
import { loginDeepseekWeb } from "../../providers/deepseek-web-auth.js";
import { loginClaudeWeb } from "../../providers/claude-web-auth.js";
import { loginChatGPTWeb } from "../../providers/chatgpt-web-auth.js";

const WEB_PROVIDERS = [
  { id: "deepseek-web", label: "DeepSeek Web", build: buildDeepseekWebProvider, login: loginDeepseekWeb },
  { id: "claude-web", label: "Claude Web", build: buildClaudeWebProvider, login: loginClaudeWeb },
  { id: "chatgpt-web", label: "ChatGPT Web", build: buildChatGPTWebProvider, login: loginChatGPTWeb },
];

export default definePluginEntry({
  id: "web-providers",
  name: "Web Providers",
  register(api) {
    for (const p of WEB_PROVIDERS) {
      api.registerProvider({
        id: p.id,
        label: p.label,
        auth: [
          {
            id: "web",
            label: "Web Login",
            kind: "custom",
            run: async (ctx) => {
              const result = await p.login({
                onProgress: (msg) => console.log(msg),
                openUrl: ctx.openUrl,
              });
              return {
                profiles: [{
                  profileId: `${p.id}:default`,
                  credential: { type: "token", provider: p.id, token: JSON.stringify(result) }
                }]
              };
            }
          }
        ],
        discovery: {
          run: async (ctx) => {
            const auth = ctx.resolveProviderApiKey(p.id);
            const provider = await p.build({ apiKey: auth.apiKey });
            return { provider: { ...provider, apiKey: auth.apiKey } };
          }
        },
        prepareRuntimeAuth: async (ctx) => {
          // Implement auto-refresh logic here
          // For now, return existing if not expired
          if (ctx.apiKey) {
             try {
               const auth = JSON.parse(ctx.apiKey);
               // Simple check if it looks like we have valid-ish credentials
               if (auth.cookie || auth.sessionKey) {
                 return { apiKey: ctx.apiKey };
               }
             } catch {}
          }

          // If we are here, we might need to re-login.
          // In a real headless environment this is hard, but we can try to attach to existing browser if possible.
          return undefined;
        }
      });
    }
  }
});
