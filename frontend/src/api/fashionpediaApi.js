import { apiGet, apiPostForm, apiPost } from './client.js';

export function getFashionpediaStatus() {
  return apiGet('/fashionpedia/status');
}

export function detectFashionpediaGarments(file) {
  const form = new FormData();
  form.append('file', file);
  return apiPostForm('/fashionpedia/detect', form);
}

export function analyzeFashionpediaCrop(cropBase64, categoryOverride = null, nColors = 3) {
  return apiPost('/fashionpedia/analyze-crop', {
    crop_base64: cropBase64,
    category_override: categoryOverride,
    n_colors: nColors,
  });
}

export function saveFashionpediaGarments(items) {
  return apiPost('/fashionpedia/save', { items });
}
