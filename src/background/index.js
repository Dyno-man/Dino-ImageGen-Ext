import { MESSAGE } from '../shared/constants.js';

const OFFSCREEN_PATH = 'src/offscreen/offscreen.html';
const resultCache = new Map();
let creatingOffscreen;

chrome.runtime.onInstalled.addListener(({ reason }) => {
  if (reason === 'install') chrome.runtime.openOptionsPage();
});

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (message.type === MESSAGE.ANALYZE_IMAGE) {
    handleAnalyze(message.payload, sender).then(sendResponse).catch((error) => {
      sendResponse({ ok: false, error: error instanceof Error ? error.message : String(error) });
    });
    return true;
  }
  if ([MESSAGE.WARM_MODEL, MESSAGE.MODEL_STATUS].includes(message.type)) {
    forwardToOffscreen(message).then(sendResponse).catch((error) => {
      sendResponse({ ok: false, state: 'error', error: error instanceof Error ? error.message : String(error) });
    });
    return true;
  }
});

async function handleAnalyze(payload, sender) {
  const cacheKey = `${payload.source}|${payload.naturalWidth}x${payload.naturalHeight}`;
  if (resultCache.has(cacheKey)) return { ...resultCache.get(cacheKey), requestId: payload.requestId, cached: true };

  const result = await forwardToOffscreen({ type: MESSAGE.OFFSCREEN_ANALYZE, payload });
  if (result?.ok) {
    resultCache.set(cacheKey, { ...result, requestId: undefined });
    if (resultCache.size > 150) resultCache.delete(resultCache.keys().next().value);
    updateBadge(sender.tab?.id, result.score);
  }
  return result;
}

async function forwardToOffscreen(message) {
  await ensureOffscreenDocument();
  return chrome.runtime.sendMessage(message);
}

async function ensureOffscreenDocument() {
  const offscreenUrl = chrome.runtime.getURL(OFFSCREEN_PATH);
  const contexts = await chrome.runtime.getContexts({
    contextTypes: ['OFFSCREEN_DOCUMENT'],
    documentUrls: [offscreenUrl]
  });
  if (contexts.length) return;
  if (!creatingOffscreen) {
    creatingOffscreen = chrome.offscreen.createDocument({
      url: OFFSCREEN_PATH,
      reasons: ['WORKERS'],
      justification: 'Run the bundled image classifier and canvas analysis entirely inside Chrome.'
    }).finally(() => {
      creatingOffscreen = undefined;
    });
  }
  await creatingOffscreen;
}

function updateBadge(tabId, score) {
  if (!tabId) return;
  const text = score >= 0.65 ? 'AI' : '';
  chrome.action.setBadgeText({ tabId, text });
  chrome.action.setBadgeBackgroundColor({ tabId, color: score >= 0.65 ? '#D84E42' : '#0F8A70' });
}
