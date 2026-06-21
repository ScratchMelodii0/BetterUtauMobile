using System;
using System.Collections.Generic;
using System.IO;
using System.Linq;
using Microsoft.ML.OnnxRuntime;
using Microsoft.ML.OnnxRuntime.Tensors;
using Serilog;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// Wraps the HuBERT / ContentVec ONNX model that turns 16 kHz mono audio into
    /// per-frame content features ([1, frames, dim]). These features are the input
    /// to the RVC generator and the thing the retrieval index operates on.
    /// </summary>
    public class RvcContentVec : IDisposable {
        public const int SampleRate = 16000; // ContentVec is trained on 16 kHz.
        public readonly int Dim;
        readonly InferenceSession session;
        readonly string inputName;

        public RvcContentVec(string modelPath, int featureDim) {
            Dim = featureDim;
            var bytes = File.ReadAllBytes(modelPath);
            session = Onnx.getInferenceSession(bytes);
            // ContentVec exports vary in input naming ("source", "audio", "input").
            // Pick the first declared input so we don't hard-code a single convention.
            inputName = session.InputNames.FirstOrDefault() ?? "source";
        }

        /// <summary>
        /// Extract features from a 16 kHz mono waveform. Returns a flat
        /// [frames * Dim] array plus the frame count, or null on failure.
        /// </summary>
        public (float[] features, int frames)? Extract(float[] audio16k) {
            try {
                // Most exports expect shape [1, 1, samples] or [1, samples].
                DenseTensor<float> tensor;
                var declared = session.InputMetadata.TryGetValue(inputName, out var meta) ? meta.Dimensions.Length : 3;
                if (declared == 2) {
                    tensor = new DenseTensor<float>(audio16k, new[] { 1, audio16k.Length });
                } else {
                    tensor = new DenseTensor<float>(audio16k, new[] { 1, 1, audio16k.Length });
                }
                var inputs = new List<NamedOnnxValue> {
                    NamedOnnxValue.CreateFromTensor(inputName, tensor)
                };
                using var outputs = session.Run(inputs);
                var outTensor = outputs.First().AsTensor<float>();
                // Expected [1, frames, dim] (dim may be last). Flatten to [frames*dim].
                var dims = outTensor.Dimensions;
                int frames, dim;
                if (dims.Length == 3) {
                    frames = dims[1];
                    dim = dims[2];
                } else if (dims.Length == 2) {
                    frames = dims[0];
                    dim = dims[1];
                } else {
                    Log.Error($"Unexpected ContentVec output rank {dims.Length}");
                    return null;
                }
                if (dim != Dim) {
                    Log.Warning($"ContentVec output dim {dim} != configured {Dim}; using model dim.");
                }
                return (outTensor.ToArray(), frames);
            } catch (Exception e) {
                Log.Error(e, "ContentVec feature extraction failed.");
                return null;
            }
        }

        public void Dispose() {
            session?.Dispose();
            GC.SuppressFinalize(this);
        }
    }
}
