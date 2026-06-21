using System;
using System.IO;
using Serilog;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// Retrieval index for RVC v2. The reference implementation uses a faiss IVF
    /// index; faiss has no managed binding suitable for Android, so we ship a
    /// brute-force KNN over a flat feature bank instead. For the modest bank sizes
    /// found in distributed voicebanks (a few thousand to a few tens of thousands
    /// of vectors) this is fast enough on mobile, and it keeps the dependency
    /// surface to zero.
    ///
    /// Expected file format (produced by the packaging tooling):
    ///   - magic   : 4 bytes  "RVCI"
    ///   - version : int32    = 1
    ///   - count   : int32    number of vectors (n)
    ///   - dim     : int32    feature dimension (256 for v1, 768 for v2)
    ///   - data    : float32[n * dim], row-major, little-endian
    ///
    /// A headerless raw float32 [n, dim] matrix is also accepted when the caller
    /// supplies <paramref name="dim"/> and the file size is divisible by dim.
    /// </summary>
    public class RvcIndex {
        public readonly int Dim;
        public readonly int Count;
        readonly float[] data;        // flat [Count * Dim]
        readonly float[] normSq;      // precomputed ||v||^2 per row for fast distance

        RvcIndex(float[] data, int count, int dim) {
            this.data = data;
            Count = count;
            Dim = dim;
            normSq = new float[count];
            for (int i = 0; i < count; i++) {
                float s = 0f;
                int off = i * dim;
                for (int j = 0; j < dim; j++) {
                    float v = data[off + j];
                    s += v * v;
                }
                normSq[i] = s;
            }
        }

        /// <summary>Loads an index, returning null if the file is missing or unreadable.</summary>
        public static RvcIndex? Load(string path, int expectedDim) {
            try {
                if (string.IsNullOrEmpty(path) || !File.Exists(path)) {
                    return null;
                }
                var bytes = File.ReadAllBytes(path);
                // Magic-header format
                if (bytes.Length >= 16 &&
                    bytes[0] == (byte)'R' && bytes[1] == (byte)'V' &&
                    bytes[2] == (byte)'C' && bytes[3] == (byte)'I') {
                    int count = BitConverter.ToInt32(bytes, 8);
                    int dim = BitConverter.ToInt32(bytes, 12);
                    int floats = count * dim;
                    if (floats <= 0 || 16 + floats * 4 > bytes.Length) {
                        Log.Error($"RVC index header is inconsistent: {path}");
                        return null;
                    }
                    var data = new float[floats];
                    Buffer.BlockCopy(bytes, 16, data, 0, floats * 4);
                    return new RvcIndex(data, count, dim);
                }
                // Headerless raw float32 matrix
                if (expectedDim > 0 && bytes.Length % (expectedDim * 4) == 0) {
                    int count = bytes.Length / (expectedDim * 4);
                    var data = new float[count * expectedDim];
                    Buffer.BlockCopy(bytes, 0, data, 0, bytes.Length);
                    return new RvcIndex(data, count, expectedDim);
                }
                Log.Warning($"Unrecognized RVC index format, skipping retrieval: {path}");
                return null;
            } catch (Exception e) {
                Log.Error(e, $"Failed to load RVC index from {path}");
                return null;
            }
        }

        /// <summary>
        /// Blend each feature frame with the mean of its <paramref name="k"/> nearest
        /// neighbours in the bank, weighted by <paramref name="indexRate"/>.
        /// <c>out = (1 - rate) * feature + rate * knnMean</c>.
        /// Operates in place on <paramref name="features"/> ([frames, Dim], row-major).
        /// </summary>
        public void Retrieve(float[] features, int frames, double indexRate, int k = 8) {
            if (indexRate <= 0 || Count == 0) {
                return;
            }
            float rate = (float)Math.Clamp(indexRate, 0.0, 1.0);
            int kk = Math.Min(k, Count);
            // Reusable scratch for the k best (distance, rowIndex) per frame.
            var bestDist = new float[kk];
            var bestIdx = new int[kk];
            var acc = new float[Dim];

            for (int f = 0; f < frames; f++) {
                int qOff = f * Dim;
                for (int n = 0; n < kk; n++) {
                    bestDist[n] = float.MaxValue;
                    bestIdx[n] = -1;
                }
                // Squared-euclidean = ||q||^2 + ||v||^2 - 2 q.v ; ||q||^2 is constant
                // across candidates for a fixed frame, so it does not affect ranking.
                for (int i = 0; i < Count; i++) {
                    int vOff = i * Dim;
                    float dot = 0f;
                    for (int j = 0; j < Dim; j++) {
                        dot += features[qOff + j] * data[vOff + j];
                    }
                    float dist = normSq[i] - 2f * dot; // monotonic in true distance
                    // Insert into the bounded top-k (small kk -> linear insert is fine).
                    if (dist < bestDist[kk - 1]) {
                        int p = kk - 1;
                        while (p > 0 && bestDist[p - 1] > dist) {
                            bestDist[p] = bestDist[p - 1];
                            bestIdx[p] = bestIdx[p - 1];
                            p--;
                        }
                        bestDist[p] = dist;
                        bestIdx[p] = i;
                    }
                }
                // Mean of the k nearest retrieved vectors.
                Array.Clear(acc, 0, Dim);
                int valid = 0;
                for (int n = 0; n < kk; n++) {
                    if (bestIdx[n] < 0) {
                        continue;
                    }
                    int vOff = bestIdx[n] * Dim;
                    for (int j = 0; j < Dim; j++) {
                        acc[j] += data[vOff + j];
                    }
                    valid++;
                }
                if (valid == 0) {
                    continue;
                }
                float inv = 1f / valid;
                for (int j = 0; j < Dim; j++) {
                    float retrieved = acc[j] * inv;
                    features[qOff + j] = (1f - rate) * features[qOff + j] + rate * retrieved;
                }
            }
        }
    }
}
