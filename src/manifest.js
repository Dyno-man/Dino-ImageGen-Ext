export default {
  manifest_version: 3,
  name: 'Proofmark — Local AI Image Detector',
  short_name: 'Proofmark',
  version: '0.1.0',
  description: 'Automatically flags likely AI-generated images. Every pixel stays in your browser.',
  minimum_chrome_version: '116',
  permissions: ['storage', 'offscreen', 'activeTab'],
  host_permissions: ['http://*/*', 'https://*/*'],
  background: {
    service_worker: 'src/background/index.js',
    type: 'module'
  },
  action: {
    default_title: 'Proofmark',
    default_popup: 'src/popup/popup.html'
  },
  options_page: 'src/options/options.html',
  content_scripts: [
    {
      matches: ['http://*/*', 'https://*/*'],
      js: ['src/content/index.js'],
      run_at: 'document_idle'
    }
  ],
  web_accessible_resources: [
    {
      resources: ['src/offscreen/offscreen.html'],
      matches: ['<all_urls>']
    }
  ],
  content_security_policy: {
    extension_pages: "script-src 'self' 'wasm-unsafe-eval'; object-src 'self'"
  }
};
