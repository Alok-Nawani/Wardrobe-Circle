/**
 * src/pages/AddClothing.jsx
 * ==========================
 * Editorial Add Clothing page acting as an AI Scanner.
 */

import { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import UploadZone from '../components/UploadZone.jsx';
import AnalysisCard from '../components/AnalysisCard.jsx';
import { Toast, useToast } from '../components/ui/Toast.jsx';
import { addWardrobeItem } from '../api/wardrobeApi.js';
import { analyzeClothing, findSimilarClothing } from '../api/clothingApi.js';
import { detectFashionpediaGarments, analyzeFashionpediaCrop, saveFashionpediaGarments } from '../api/fashionpediaApi.js';
import { useWardrobeContext } from '../context/WardrobeContext.jsx';

const VALID_CATEGORIES = ['Tops', 'Bottoms', 'Dresses', 'Outerwear', 'Footwear', 'Accessories'];

export default function AddClothing() {
  const navigate = useNavigate();
  const { addItem } = useWardrobeContext();
  const { toast, show, hide } = useToast();

  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [loading, setLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState(null);
  const [savedItem, setSavedItem] = useState(null);
  const [analysis, setAnalysis] = useState(null);
  const [similar, setSimilar] = useState(null);
  const [selectedCategory, setSelectedCategory] = useState('');
  const [detectedGarments, setDetectedGarments] = useState([]);
  const [selectedGarmentIds, setSelectedGarmentIds] = useState(new Set());
  const [noGarmentsDetected, setNoGarmentsDetected] = useState(false);
  const [segmentationUnavailable, setSegmentationUnavailable] = useState(false);
  const [detectionImageSize, setDetectionImageSize] = useState(null);

  const handleFile = (f) => {
    setFile(f);
    setPreview(URL.createObjectURL(f));
    setSavedItem(null);
    setAnalysis(null);
    setSimilar(null);
    setSelectedCategory('');
    setDetectedGarments([]);
    setSelectedGarmentIds(new Set());
    setNoGarmentsDetected(false);
    setSegmentationUnavailable(false);
    setDetectionImageSize(null);
    setError(null);
  };

  const handleAnalyze = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setSegmentationUnavailable(false);

    try {
      setStatus('Detecting garments...');
      const detectionResult = await detectFashionpediaGarments(file);
      setDetectionImageSize({ width: detectionResult.original_width, height: detectionResult.original_height });
      if (!detectionResult.detections?.length) {
        setDetectedGarments([]);
        setNoGarmentsDetected(true);
        return;
      }

      const reviewed = await Promise.all(detectionResult.detections.map(async (item) => {
        const cropAnalysis = await analyzeFashionpediaCrop(
          item.crop_base64,
          null,
          3,
        );
        const reviewCategory = VALID_CATEGORIES.includes(cropAnalysis.category)
          ? cropAnalysis.category
          : item.wardrobe_category;
        return { ...item, analysis: cropAnalysis, reviewCategory };
      }));
      setDetectedGarments(reviewed);
      setSelectedGarmentIds(new Set(reviewed.map((item) => item.id)));
      setNoGarmentsDetected(false);
      setStatus('Review detected garments');
    } catch (e) {
      if (e.status === 503) {
        setSegmentationUnavailable(true);
        setError(e.message);
      } else {
        setError(e.message);
      }
    } finally {
      setLoading(false);
      setStatus('');
    }
  };

  const handleUseFullPhotoScanner = async () => {
    if (!file) return;
    setLoading(true);
    setError(null);
    setSegmentationUnavailable(false);
    try {
      setStatus('Analyzing full photograph...');
      const analysisResult = await analyzeClothing(file);
      setAnalysis(analysisResult);
      setSelectedCategory(analysisResult.category || 'Tops');
      setStatus('Cross-referencing catalog...');
      findSimilarClothing(file, 5).then(setSimilar).catch(() => {});
    } catch (e) {
      setError(e.message);
    } finally {
      setLoading(false);
      setStatus('');
    }
  };

  const handleSaveDetectedGarments = async () => {
    const selected = detectedGarments.filter((item) => selectedGarmentIds.has(item.id));
    if (!selected.length) {
      setError('Select at least one detected garment.');
      return;
    }

    setSaving(true);
    setError(null);
    try {
      setStatus('Adding detected pieces...');
      const response = await saveFashionpediaGarments(selected.map((item) => {
        const analysis = item.analysis || {};
        return {
          crop_base64: item.crop_base64,
          category: item.reviewCategory || item.wardrobe_category,
          dominant_color: analysis.dominant_color,
          dominant_hex: analysis.dominant_hex,
          color_palette: analysis.color_palette || [],
          color_distribution: analysis.color_distribution || [],
          attributes: analysis.attributes || {},
          confidence: analysis.confidence,
        };
      }));
      response.saved.forEach(addItem);
      show(`${response.count} piece${response.count === 1 ? '' : 's'} added to collection`);
      setDetectedGarments([]);
      setSavedItem(response.saved[0] || null);
    } catch (e) {
      setError(e.message);
    } finally {
      setSaving(false);
      setStatus('');
    }
  };

  const handleSaveToWardrobe = async () => {
    if (!file) return;
    setSaving(true);
    setError(null);

    try {
      setStatus('Adding to collection...');
      const record = await addWardrobeItem(file, selectedCategory);
      setSavedItem(record);
      addItem(record);
      show(`Piece added to collection as ${selectedCategory}`);
    } catch (e) {
      setError(e.message);
    } finally {
      setSaving(false);
      setStatus('');
    }
  };

  return (
    <div className="flex flex-col gap-10 animate-fade-in max-w-5xl mx-auto">
      {toast && <Toast message={toast.message} type={toast.type} onClose={hide} />}

      <section className="text-center max-w-2xl mx-auto space-y-4">
        <p className="editorial-subheading">Scanner</p>
        <h1 className="editorial-heading">Add to your collection</h1>
        <p className="text-brand-subtext">Upload a piece you own. The AI extracts its visual signature automatically.</p>
      </section>

      {!file && (
        <section className="mt-8 animate-slide-up">
          <UploadZone onFile={handleFile} />
        </section>
      )}

      {file && (
        <section className="grid lg:grid-cols-2 gap-12 items-start mt-8">
          {/* LEFT: Image */}
          <div className="clothing-image-container aspect-[3/4] sticky top-32 animate-zoom-in">
            <img src={preview} alt="Upload" className="clothing-image" />
          </div>

          {/* RIGHT: Analysis / Actions */}
          <div className="flex flex-col gap-8 animate-slide-up">
            {!savedItem && !analysis && !segmentationUnavailable && !noGarmentsDetected && (
              <div className="flex flex-col items-start gap-6 border-l border-brand-border pl-8 py-4">
                <h3 className="font-serif text-2xl">Ready for analysis</h3>
                <p className="text-sm text-brand-subtext">{file.name} • {(file.size/1024).toFixed(0)} KB</p>
                <div className="flex gap-4">
                  <button onClick={handleAnalyze} disabled={loading} className="btn-primary">
                    {loading ? status : 'Scan & Analyze'}
                  </button>
                  <button onClick={() => setFile(null)} disabled={loading} className="btn-ghost">Discard</button>
                </div>
              </div>
            )}

            {error && <div className="text-red-600 text-sm border-l-2 border-red-600 pl-4">{error}</div>}

            {noGarmentsDetected && (
              <div className="border-l-2 border-brand-border pl-4 py-2 text-sm text-brand-subtext" role="status">
                No clothing was detected in this photograph. Try a clearer, better-lit image with the garments less obstructed, or choose another photo.
                <div className="flex gap-3 mt-3">
                  <button type="button" className="btn-secondary" onClick={() => setNoGarmentsDetected(false)}>
                    Try this photo again
                  </button>
                  <button type="button" className="btn-ghost" onClick={() => setFile(null)}>
                    Choose another photo
                  </button>
                </div>
              </div>
            )}

            {segmentationUnavailable && (
              <div className="border-l-2 border-brand-border pl-4 py-2 text-sm text-brand-subtext" role="status">
                Garment segmentation is unavailable, so this photograph has not been analyzed or saved. You can retry detection or explicitly use the existing full-photo scanner.
                <div className="flex gap-3 mt-3">
                  <button type="button" className="btn-secondary" onClick={handleAnalyze} disabled={loading}>
                    Retry detection
                  </button>
                  <button type="button" className="btn-ghost" onClick={handleUseFullPhotoScanner} disabled={loading}>
                    Use full-photo scanner
                  </button>
                </div>
              </div>
            )}
            {detectedGarments.length > 0 && (
              <div className="flex flex-col gap-5">
                <div>
                  <p className="editorial-subheading">Detection Review</p>
                  <h3 className="font-serif text-2xl">Detected garments</h3>
                </div>
                {detectionImageSize && (
                  <figure className="space-y-2">
                    <div
                      className="relative w-full overflow-hidden border border-brand-border bg-[#f4f2ed]"
                      style={{ aspectRatio: `${detectionImageSize.width} / ${detectionImageSize.height}` }}
                    >
                      <img src={preview} alt="Original photograph" className="absolute inset-0 h-full w-full object-contain" />
                      {detectedGarments.map((item) => item.mask_base64 && (
                        <img
                          key={`mask-${item.id}`}
                          src={`data:image/png;base64,${item.mask_base64}`}
                          alt=""
                          aria-hidden="true"
                          className="absolute inset-0 h-full w-full object-contain opacity-35 mix-blend-screen pointer-events-none"
                        />
                      ))}
                      <svg
                        className="absolute inset-0 h-full w-full pointer-events-none"
                        viewBox={`0 0 ${detectionImageSize.width} ${detectionImageSize.height}`}
                        preserveAspectRatio="none"
                        role="img"
                        aria-label="Detected garment bounding boxes"
                      >
                        {detectedGarments.map((item, index) => {
                          const [x1, y1, x2, y2] = item.bbox;
                          const stroke = ['#d1495b', '#00798c', '#edae49', '#30638e', '#5a9367', '#7b2cbf'][index % 6];
                          return (
                            <g key={`box-${item.id}`}>
                              <rect x={x1} y={y1} width={x2 - x1} height={y2 - y1} fill="none" stroke={stroke} strokeWidth={Math.max(2, detectionImageSize.width / 400)} />
                              <text x={x1} y={Math.max(16, y1 - 4)} fill="white" stroke="black" strokeWidth="0.7" paintOrder="stroke" fontSize={Math.max(14, detectionImageSize.width / 55)}>
                                {item.wardrobe_category} {Math.round(item.confidence * 100)}%
                              </text>
                            </g>
                          );
                        })}
                      </svg>
                    </div>
                    <figcaption className="text-xs text-brand-subtext">Original image with model segmentation masks and bounding boxes.</figcaption>
                  </figure>
                )}
                <div className="grid grid-cols-1 sm:grid-cols-2 gap-4">
                  {detectedGarments.map((item) => {
                    const checked = selectedGarmentIds.has(item.id);
                    return (
                      <article key={item.id} className="border border-brand-border bg-white p-3 space-y-3">
                        <label className="flex items-start gap-3 cursor-pointer">
                          <input
                            type="checkbox"
                            checked={checked}
                            onChange={(event) => {
                              setSelectedGarmentIds((previous) => {
                                const next = new Set(previous);
                                if (event.target.checked) next.add(item.id);
                                else next.delete(item.id);
                                return next;
                              });
                            }}
                            className="mt-1"
                          />
                          <img
                            src={`data:image/png;base64,${item.crop_base64}`}
                            alt={`${item.category_name || item.wardrobe_category} garment crop`}
                            className="w-24 h-28 object-contain border border-brand-border bg-[#f4f2ed]"
                          />
                          <div className="min-w-0">
                            <p className="font-serif text-lg">{item.wardrobe_category}</p>
                            <p className="text-xs text-brand-subtext">
                              Fashionpedia {item.category_name || `category ${item.category_id}`} · {Math.round(item.confidence * 100)}%
                            </p>
                            {item.analysis && (
                              <p className="text-xs mt-2">
                                Classified as {item.analysis.category} ({Math.round(item.analysis.confidence * 100)}%)
                              </p>
                            )}
                            {item.analysis?.dominant_color && (
                              <p className="text-xs text-brand-subtext mt-1">
                                {item.analysis.dominant_color}
                              </p>
                            )}
                            {item.localized_attributes?.length > 0 && (
                              <p className="text-[11px] text-brand-subtext mt-2">
                                Attribute channels: {item.localized_attributes.slice(0, 5).map((attribute) => (
                                  `#${attribute.channel_index} ${Math.round(attribute.score * 100)}%`
                                )).join(', ')}
                              </p>
                            )}
                          </div>
                        </label>
                        <label className="block text-[11px] uppercase tracking-widest text-brand-subtext">
                          Wardrobe category
                          <select
                            value={item.reviewCategory || item.wardrobe_category}
                            onChange={(event) => setDetectedGarments((previous) => previous.map((entry) => (
                              entry.id === item.id ? { ...entry, reviewCategory: event.target.value } : entry
                            )))}
                            className="mt-1 w-full bg-white border border-brand-border px-3 py-2 text-sm text-brand-text"
                          >
                            {VALID_CATEGORIES.map((category) => <option key={category} value={category}>{category}</option>)}
                          </select>
                        </label>
                        {item.mask_base64 && (
                          <img
                            src={`data:image/png;base64,${item.mask_base64}`}
                            alt="Segmentation mask"
                            className="w-full h-28 object-contain border border-brand-border bg-white"
                          />
                        )}
                      </article>
                    );
                  })}
                </div>
                <div className="flex gap-3">
                  <button
                    onClick={handleSaveDetectedGarments}
                    disabled={saving}
                    className="btn-primary"
                  >
                    {saving ? 'Adding...' : `Save selected (${selectedGarmentIds.size})`}
                  </button>
                  <button onClick={() => setDetectedGarments([])} disabled={saving} className="btn-ghost">
                    Back
                  </button>
                </div>
              </div>
            )}

            {analysis && (
              <div className="flex flex-col gap-8">
                {/* Manual Override & Confirmation Panel */}
                {!savedItem && (
                  <div className="p-6 bg-[#f4f2ed] border border-brand-border space-y-4 animate-fade-in">
                    <div className="flex items-center justify-between">
                      <span className="text-xs uppercase tracking-widest font-semibold text-brand-text">
                        Verify Category
                      </span>
                      {selectedCategory !== analysis.category ? (
                        <span className="text-[10px] uppercase tracking-widest text-brand-accent font-semibold px-2 py-0.5 bg-brand-accent/10 border border-brand-accent/30 rounded">
                          User Adjusted
                        </span>
                      ) : (
                        <span className="text-[10px] uppercase tracking-widest text-brand-subtext">
                          AI Suggested
                        </span>
                      )}
                    </div>

                    {analysis.confidence < 0.6 && (
                      <div className="text-xs text-amber-900 bg-amber-50/80 border border-amber-200/80 p-2.5 rounded flex items-start gap-2">
                        <span className="text-amber-600 font-bold">!</span>
                        <span>
                          Model confidence is moderate ({Math.round(analysis.confidence * 100)}%). Please confirm if this garment is Bottoms, Tops, or another category.
                        </span>
                      </div>
                    )}

                    <div className="space-y-2">
                      <label className="text-[11px] uppercase tracking-widest text-brand-subtext block">
                        Category
                      </label>
                      <select
                        id="category-override-select"
                        value={selectedCategory}
                        onChange={(e) => setSelectedCategory(e.target.value)}
                        className="w-full bg-white border border-brand-border px-3 py-2 text-sm text-brand-text focus:outline-none focus:border-brand-accent transition-colors"
                      >
                        {VALID_CATEGORIES.map(cat => (
                          <option key={cat} value={cat}>
                            {cat} {cat === analysis.category ? '(Predicted)' : ''}
                          </option>
                        ))}
                      </select>
                    </div>

                    {/* Quick selection chips */}
                    <div className="flex flex-wrap gap-2 pt-1">
                      {VALID_CATEGORIES.map(cat => (
                        <button
                          key={cat}
                          type="button"
                          onClick={() => setSelectedCategory(cat)}
                          className={`px-2.5 py-1 text-xs uppercase tracking-wider transition-colors border ${
                            selectedCategory === cat
                              ? 'bg-brand-text text-white border-brand-text shadow-sm'
                              : 'bg-white text-brand-subtext border-brand-border hover:border-brand-text'
                          }`}
                        >
                          {cat}
                        </button>
                      ))}
                    </div>

                    <div className="pt-3 flex gap-3">
                      <button
                        onClick={handleSaveToWardrobe}
                        disabled={saving}
                        className="btn-primary w-full shadow"
                      >
                        {saving ? 'Adding...' : `Save as ${selectedCategory}`}
                      </button>
                      <button
                        onClick={() => setFile(null)}
                        disabled={saving}
                        className="btn-ghost shrink-0"
                      >
                        Discard
                      </button>
                    </div>
                  </div>
                )}

                <AnalysisCard analysis={analysis} similar={similar} saved={!!savedItem} />
              </div>
            )}

            {savedItem && (
              <div className="flex gap-4 pt-8 border-t border-brand-border mt-8">
                <button onClick={() => navigate('/wardrobe')} className="btn-primary">View in Wardrobe</button>
                <button onClick={() => setFile(null)} className="btn-secondary">Add Another</button>
              </div>
            )}
          </div>
        </section>
      )}
    </div>
  );
}
