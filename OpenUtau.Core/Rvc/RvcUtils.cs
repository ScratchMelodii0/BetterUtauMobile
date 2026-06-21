using System;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// Small, dependency-free numeric helpers for the RVC pipeline.
    /// Kept allocation-light and branch-simple so they stay cheap on low-end
    /// Android CPUs (no SIMD assumptions, no LINQ in hot loops).
    /// </summary>
    public static class RvcUtils {
        /// <summary>
        /// Linear-interpolation resampler for mono PCM. Good enough for the
        /// intermediate 16 kHz HuBERT feed and acceptable for the final 44.1 kHz
        /// output on mobile.
        /// TODO: swap in NAudio's WdlResamplingSampleProvider for higher-quality
        /// final output when not in low-memory mode.
        /// </summary>
        public static float[] Resample(float[] input, int srcRate, int dstRate) {
            if (input == null || input.Length == 0 || srcRate == dstRate) {
                return input;
            }
            double ratio = (double)dstRate / srcRate;
            int outLen = Math.Max(1, (int)Math.Round(input.Length * ratio));
            var output = new float[outLen];
            double step = (double)(input.Length - 1) / Math.Max(1, outLen - 1);
            for (int i = 0; i < outLen; i++) {
                double pos = i * step;
                int x0 = (int)pos;
                int x1 = Math.Min(x0 + 1, input.Length - 1);
                float frac = (float)(pos - x0);
                output[i] = input[x0] + (input[x1] - input[x0]) * frac;
            }
            return output;
        }

        /// <summary>
        /// Resample a per-frame curve (e.g. f0 in Hz) to a new frame count using
        /// linear interpolation. Used to align the score f0 to the HuBERT frame rate.
        /// </summary>
        public static float[] ResampleCurve(float[] curve, int length) {
            if (curve == null || curve.Length == 0) {
                return new float[length];
            }
            if (curve.Length == length) {
                return curve;
            }
            var result = new float[length];
            if (length == 1) {
                result[0] = curve[0];
                return result;
            }
            double step = (double)(curve.Length - 1) / (length - 1);
            for (int i = 0; i < length; i++) {
                double pos = i * step;
                int x0 = (int)pos;
                int x1 = Math.Min(x0 + 1, curve.Length - 1);
                float frac = (float)(pos - x0);
                result[i] = curve[x0] + (curve[x1] - curve[x0]) * frac;
            }
            return result;
        }

        /// <summary>
        /// Map continuous f0 (Hz) to RVC's coarse pitch bins (1..255). This mirrors
        /// the mel-scale quantization used by the reference RVC implementation.
        /// 0 (and out-of-range) maps to the "unvoiced" bin 0.
        /// </summary>
        public static long[] ToCoarsePitch(float[] f0) {
            const double f0Min = 50.0;
            const double f0Max = 1100.0;
            double melMin = 1127.0 * Math.Log(1.0 + f0Min / 700.0);
            double melMax = 1127.0 * Math.Log(1.0 + f0Max / 700.0);
            var coarse = new long[f0.Length];
            for (int i = 0; i < f0.Length; i++) {
                double f = f0[i];
                if (f <= 0) {
                    coarse[i] = 0;
                    continue;
                }
                double mel = 1127.0 * Math.Log(1.0 + f / 700.0);
                double bin = (mel - melMin) * 254.0 / (melMax - melMin) + 1.0;
                bin = Math.Round(bin);
                coarse[i] = (long)Math.Clamp(bin, 1, 255);
            }
            return coarse;
        }

        /// <summary>Apply a semitone pitch shift to an f0 (Hz) curve in place-safe form.</summary>
        public static float[] ShiftF0(float[] f0, int semitones) {
            if (semitones == 0) {
                return f0;
            }
            float factor = (float)Math.Pow(2.0, semitones / 12.0);
            var shifted = new float[f0.Length];
            for (int i = 0; i < f0.Length; i++) {
                shifted[i] = f0[i] > 0 ? f0[i] * factor : 0f;
            }
            return shifted;
        }
    }
}
