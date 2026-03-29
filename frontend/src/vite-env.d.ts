/// <reference types="vite/client" />

interface ImportMetaEnv {
  readonly VITE_CUSTOM_CURSOR?: string;
}

interface ImportMeta {
  readonly env: ImportMetaEnv;
}
