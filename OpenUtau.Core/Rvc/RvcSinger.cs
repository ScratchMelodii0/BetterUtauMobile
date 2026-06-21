using System;
using System.IO;
using System.Text;
using OpenUtau.Classic;
using OpenUtau.Core.DiffSinger;
using Serilog;

namespace OpenUtau.Core.Rvc {
    /// <summary>
    /// An RVC v2 voicebank. It reuses the entire DiffSinger acoustic + vocoder
    /// loading path (so base synthesis "just works") and adds the RVC conversion
    /// assets on top: the rvc.yaml manifest, the NSF-HiFiGAN generator, the
    /// ContentVec feature extractor and the optional retrieval index.
    ///
    /// Heavy ONNX sessions are lazily created and can be freed via
    /// <see cref="FreeMemory"/> for aggressive memory management on Android.
    /// </summary>
    class RvcSinger : DiffSingerSinger {
        public RvcConfig rvcConfig;

        RvcGenerator? generator = null;
        RvcContentVec? contentVec = null;
        RvcIndex? index = null;
        bool indexLoadAttempted = false;

        public RvcSinger(Voicebank voicebank) : base(voicebank) {
            // Location is inherited from DiffSingerSinger/USinger.
            string configPath = Path.Combine(Location, "rvc.yaml");
            if (File.Exists(configPath)) {
                try {
                    rvcConfig = Core.Yaml.DefaultDeserializer.Deserialize<RvcConfig>(
                        File.ReadAllText(configPath, Encoding.UTF8));
                } catch (Exception e) {
                    Log.Error(e, $"Failed to load rvc.yaml for {Name} from {configPath}");
                    rvcConfig = new RvcConfig();
                }
            } else {
                Log.Error($"rvc.yaml not found for {Name} at {configPath}");
                rvcConfig = new RvcConfig();
            }
        }

        public RvcGenerator GetGenerator() {
            if (generator == null) {
                var path = Path.Combine(Location, rvcConfig.model);
                generator = new RvcGenerator(path);
            }
            return generator;
        }

        public RvcContentVec GetContentVec() {
            if (contentVec == null) {
                var path = Path.Combine(Location, rvcConfig.contentVec);
                contentVec = new RvcContentVec(path, rvcConfig.featureDim);
            }
            return contentVec;
        }

        /// <summary>Returns the retrieval index, or null for index-free banks.</summary>
        public RvcIndex? GetIndex() {
            if (!indexLoadAttempted) {
                indexLoadAttempted = true;
                if (!string.IsNullOrEmpty(rvcConfig.index)) {
                    var path = Path.Combine(Location, rvcConfig.index);
                    index = RvcIndex.Load(path, rvcConfig.featureDim);
                }
            }
            return index;
        }

        public override void FreeMemory() {
            base.FreeMemory(); // frees acoustic/vocoder sessions
            Log.Information($"Freeing RVC memory for singer {Id}");
            if (generator != null) {
                lock (generator) {
                    generator?.Dispose();
                }
                generator = null;
            }
            if (contentVec != null) {
                lock (contentVec) {
                    contentVec?.Dispose();
                }
                contentVec = null;
            }
            // The index is a managed float array; drop the reference so GC can reclaim it.
            index = null;
            indexLoadAttempted = false;
        }
    }
}
