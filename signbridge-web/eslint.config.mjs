import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";
import jsxA11y from "eslint-plugin-jsx-a11y";

const eslintConfig = defineConfig([
  ...nextVitals,
  ...nextTs,
  // Accessibility: enforce the strict jsx-a11y rule set on all UI code.
  {
    files: ["app/**/*.tsx", "components/**/*.tsx"],
    rules: {
      ...jsxA11y.flatConfigs.strict.rules,
      // Icon-only buttons and links must have an accessible name.
      "jsx-a11y/control-has-associated-label": [
        "error",
        { labelAttributes: ["aria-label", "title"], controlComponents: [], depth: 4, ignoreElements: ["audio", "canvas", "embed", "input", "textarea", "tr", "video", "select", "option", "th", "td"] },
      ],
    },
  },
  // Override default ignores of eslint-config-next.
  globalIgnores([
    // Default ignores of eslint-config-next:
    ".next/**",
    "out/**",
    "build/**",
    "next-env.d.ts",
    // Vendored MediaPipe WASM/JS loaders:
    "public/mediapipe/**",
  ]),
]);

export default eslintConfig;
