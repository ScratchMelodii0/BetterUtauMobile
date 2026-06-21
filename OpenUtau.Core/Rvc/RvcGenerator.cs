using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Serilog;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// Wraps the RVC v2 NSF-HiFiGAN generator (net_g) exported to ONNX. Mirrors the
    /// structure of <see cref="OpenUtau.Core.DiffSinger.DsVocoder"/>.
    ///
    /// The standard RVC v2 ONNX generator declares these inputs (names can differ
    /// slightly between export scripts, so we resolve them defensively):
    ///   phone   : float [1, frames, dim]  - HuBERT/ContentVec features
    ///   phone_lengths : int64 [1]
    ///   pitch   : int64 [1, frames]       - coarse f0 bins (1..255)
    ///   pitchf  : float [1, frames]       - f0 in Hz
    ///   ds/sid  : int64 [1]               - speaker id
    /// Output: float [1, samples] (or [1, 1, samples]).
    /// </summary>
    public class RvcGenerator : IDisposable {
        readonly InferenceSession session;
        readonly HashSet<string> inputNames;

        public RvcGenerator(string modelPath) {
            var bytes = File.ReadAllBytes(modelPath);
            session = Onnx.getInferenceSession(bytes);
            inputNames = session.InputNames.ToHashSet();
        }

        static string? Resolve(HashSet<string> names, params string[] candidates) {
            foreach (var c in candidates) {
                if (names.Contains(c)) {
                    return c;
                }
            }
            return null;
        }

        /// <summary>
        /// Run the generator. <paramref name="features"/> is flat [frames * dim].
        /// Returns the waveform at the generator's native sample rate, or null if
        /// the model's I/O is incompatible (caller should then fall back).
        /// </summary>
        public float[]? Infer(float[] features, int frames, int dim, long[] coarsePitch, float[] pitchF, int speakerId) {
            try {
                var inputs = new List<NamedOnnxValue>();

                var phoneName = Resolve(inputNames, "phone", "feats", "c");
                if (phoneName == null) {
                    Log.Error("RVC generator has no recognizable feature input (phone/feats/c).");
                    return null;
                }
                inputs.Add(NamedOnnxValue.CreateFromTensor(phoneName,
                    new DenseTensor<float>(features, new[] { 1, frames, dim })));

                var lenName = Resolve(inputNames, "phone_lengths", "feats_lengths", "lengths");
                if (lenName != null) {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(lenName,
                        new DenseTensor<long>(new long[] { frames }, new[] { 1 })));
                }

                var pitchName = Resolve(inputNames, "pitch");
                if (pitchName != null) {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(pitchName,
                        new DenseTensor<long>(coarsePitch, new[] { 1, frames })));
                }

                var pitchfName = Resolve(inputNames, "pitchf", "nsff0", "f0");
                if (pitchfName != null) {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(pitchfName,
                        new DenseTensor<float>(pitchF, new[] { 1, frames })));
                }

                var sidName = Resolve(inputNames, "ds", "sid", "g");
                if (sidName != null) {
                    inputs.Add(NamedOnnxValue.CreateFromTensor(sidName,
                        new DenseTensor<long>(new long[] { speakerId }, new[] { 1 })));
                }

                // Some exports take a random noise input ("rnd"). Provide zeros so the
                // render is deterministic and cacheable.
                var rndName = Resolve(inputNames, "rnd", "noise");
                if (rndName != null && session.InputMetadata.TryGetValue(rndName, out var rndMeta)) {
                    int channels = rndMeta.Dimensions.Length >= 2 && rndMeta.Dimensions[1] > 0
                        ? rndMeta.Dimensions[1] : 192;
                    var rnd = new float[channels * frames];
                    inputs.Add(NamedOnnxValue.CreateFromTensor(rndName,
                        new DenseTensor<float>(rnd, new[] { 1, channels, frames })));
                }

                using var outputs = session.Run(inputs);
                var outTensor = outputs.First().AsTensor<float>();
                return outTensor.ToArray();
            } catch (Exception e) {
                Log.Error(e, "RVC generator inference failed; falling back to base audio.");
                return null;
            }
        }

        public void Dispose() {
            session?.Dispose();
            GC.SuppressFinalize(this);
        }
    }
}
