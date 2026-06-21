using System;
using YamlDotNet.Serialization;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// Schema for <c>rvc.yaml</c>, the manifest that turns a packed DiffSinger-style
    /// voicebank into a first-class RVC v2 voicebank.
    ///
    /// An RVC v2 voicebank on OpenUtau Mobile contains:
    ///   - dsconfig.yaml + acoustic.onnx + phonemes.txt + a vocoder (base synthesis,
    ///     loaded by the inherited <see cref="OpenUtau.Core.DiffSinger.DiffSingerSinger"/>).
    ///   - rvc.yaml (this file).
    ///   - generator (NSF-HiFiGAN net_g, e.g. model.onnx) for the conversion stage.
    ///   - content_vec (HuBERT/ContentVec ONNX) for feature extraction.
    ///   - an optional retrieval index (added.index packed as .bin/.npy) for KNN retrieval.
    ///
    /// All paths are relative to the voicebank folder.
    /// </summary>
    [Serializable]
    public class RvcConfig {
        /// <summary>NSF-HiFiGAN generator (net_g) exported to ONNX.</summary>
        public string model = "model.onnx";

        /// <summary>HuBERT / ContentVec feature extractor exported to ONNX.</summary>
        [YamlMember(Alias = "content_vec")] public string contentVec = "contentvec.onnx";

        /// <summary>
        /// Packed retrieval feature bank. Either a raw float32 matrix (.bin) shaped
        /// [n, dim] little-endian, or a NumPy .npy of the same. May be null/empty for
        /// index-free voicebanks. See <see cref="RvcIndex"/> for the exact format.
        /// </summary>
        public string index = "";

        /// <summary>
        /// RVC version. v2 uses 768-dim ContentVec features; v1 uses 256-dim.
        /// </summary>
        public string version = "v2";

        /// <summary>Feature dimension. 768 for v2, 256 for v1.</summary>
        [YamlMember(Alias = "feature_dim")] public int featureDim = 768;

        /// <summary>Generator output sample rate (commonly 40000 or 48000).</summary>
        [YamlMember(Alias = "sample_rate")] public int sampleRate = 40000;

        /// <summary>
        /// Whether the generator is pitch-guided (f0). RVC singing models are always
        /// pitch-guided; included for completeness / future non-f0 models.
        /// </summary>
        [YamlMember(Alias = "f0")] public bool f0 = true;

        /// <summary>
        /// Speaker id for multi-speaker generators. Single-speaker banks use 0.
        /// </summary>
        [YamlMember(Alias = "speaker_id")] public int speakerId = 0;

        /// <summary>Bank-recommended defaults. The user can still override in settings.</summary>
        [YamlMember(Alias = "default_index_rate")] public double defaultIndexRate = 0.5;
        [YamlMember(Alias = "default_protect")] public double defaultProtect = 0.33;
        [YamlMember(Alias = "default_pitch_shift")] public int defaultPitchShift = 0;
    }
}
