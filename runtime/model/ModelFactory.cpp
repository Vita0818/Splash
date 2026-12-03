#include "ModelFactory.hpp"
#include "model/DraftCheckpoint.hpp"
#include "model/ExpertStore.hpp"
#include "model/GgufTarget.hpp"
#include "model/QwenState.hpp"
#include "model/QwenTargetLoader.hpp"
#include "model/SafetensorsTarget.hpp"
#include "model/SparseRowStore.hpp"
#include "model/VisionLoader.hpp"

#include <cstdlib>
#include <sys/sysctl.h>

#include <array>
#include <bit>
#include <functional>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <string_view>
#include <utility>
#include <vector>

namespace splash::model {

void requireCompatibleModel(const LoadedModel &model) {
  if (!model.descriptor.valid() ||
      model.descriptor.draft != model.draft.layout ||
      !std::visit(
          [&](const auto &target) {
            return model.descriptor.target == TargetLayout{target.layout} &&
                   target.layout.vocabularySize ==
                       model.draft.layout.vocabularySize;
          },
          model.target)) {
    throw std::invalid_argument(
        "target and draft model interfaces are incompatible");
  }
}

std::unique_ptr<VisionLoader> planVisionLoader(const std::filesystem::path &root, const ModelDescriptor &descriptor) {
  if (descriptor.visionSource != VisionSource::Safetensors && descriptor.visionSource != VisionSource::Gguf)
    return nullptr;
  return std::make_unique<VisionLoader>(root / "vision", descriptor.visionSource, descriptor.vision);
}

ExpertProfile expertProfileFor(const ModelDescriptor &descriptor, uint32_t appleGpuFamily) noexcept {
  if (std::holds_alternative<Inkling2LoopLayout>(descriptor.target)) return ExpertProfile::Inkling;
  if (appleGpuFamily >= 10 && descriptor.targetSource == TargetSource::Gguf &&
      std::holds_alternative<Qwen4ExpLayout>(descriptor.target))
    return ExpertProfile::FlashNext;
  return ExpertProfile::Standard;
}

std::optional<CacheRoutingIdentity> LoadedModel::cacheRoutingIdentity() const noexcept {
  const ExpertStore *store = expertStore();
  if (!store) return std::nullopt;
  if (const auto *weights = std::get_if<Inkling2LoopWeights>(&target)) {
    const auto &policy = ops::inklingCacheRouting();
    if (policy.enabled(weights->layout.expertsPerToken))
      return CacheRoutingIdentity{"inkling_cache_routing", "inkling-route-cache", policy};
  }
  if (const auto policy = store->flashNextRouting(); policy.missPenalty > 0.0f)
    return CacheRoutingIdentity{"flash_next_cache_routing", "flash-next-route-cache", policy};
  return std::nullopt;
}

void writeCacheStateIdentity(std::ostream &out, const CompositeStateLayout &states, const RopeScaling &rope,
                             const std::optional<CacheRoutingIdentity> &routing) {
  const GdnStateLayout &gdn = states.target;
  const DraftStateLayout &draft = states.draft;
  out << "gdn " << gdn.layers << ' ' << gdn.convolutionHistory << ' '
      << gdn.convolutionChannels << ' ' << gdn.recurrentGroups << ' ' << gdn.recurrentRows << ' '
      << gdn.recurrentColumns;
  // Coded states share a disk format across running formats. A model without
  // GDN layers has no recurrent state format to record.
  if (gdn.layers) {
    if (gdn.cachedCodes)
      out << " codes int8 block " << SPLASH_STATE_CODEC_BLOCK << " bf16";
    else
      out << " exact " << ops::formatName(gdn.format);
  }
  if (gdn.auxiliaryBytes) out << " auxiliary " << gdn.auxiliaryBytes;
  out << '\n'
      << "draft " << draft.layers << ' ' << draft.kvHeads << ' ' << draft.headDimension << ' '
      << SPLASH_DRAFT_SLIDING_WINDOW << '\n'
      << "context " << draft.contextWidth << " q4 " << SPLASH_DRAFT_CONTEXT_GROUP << '\n';
  // Omit the default and keep enough digits to distinguish nearby factors.
  if (rope.yarn()) {
    const auto precision = out.precision(std::numeric_limits<double>::max_digits10);
    out << "rope yarn " << rope.factor << ' ' << rope.originalContextTokens << '\n';
    out.precision(precision);
  }
  if (routing)
    out << routing->namespaceTag << ' ' << std::bit_cast<uint32_t>(routing->policy.missPenalty)
        << ' ' << routing->policy.protectedRanks << '\n';
}

bool visionOnDemand(const ModelDescriptor &descriptor) noexcept {
  if (!descriptor.hasVision()) return false;
  if (!std::holds_alternative<Inkling2LoopLayout>(descriptor.target) &&
      !(descriptor.targetSource == TargetSource::Gguf && std::holds_alternative<Qwen4ExpLayout>(descriptor.target)))
    return false;
  const char *value = std::getenv("SPLASH_LAZY_VISION");
  return !value || std::string_view(value) == "1";
}

VisionTowerWeights loadVisionWeights(metal::MetalBackend &backend, WeightImages &images,
                                     const VisionLoader *loader) {
  return loader ? loadVisionTowerWeights(backend, images, *loader) : VisionTowerWeights{};
}

namespace {

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_8Layout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_8Weights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen3_6MoeLayout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen3_6MoeWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Qwen4ExpLayout &layout,
                         const QwenTargetFiles &files) {
  return loadQwen4ExpWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const FlintLayout &layout, const QwenTargetFiles &files) {
  return loadFlintWeights(backend, layout, files);
}

TargetWeights readTarget(metal::MetalBackend &backend, const Inkling2LoopLayout &layout,
                         const QwenTargetFiles &files) {
  return loadInkling2LoopWeights(backend, layout, files);
}

} // namespace

SparseRowStoreOptions streamedTableRows(const Qwen3_8Layout &) { return {}; }

SparseRowStoreOptions streamedTableRows(const Qwen3_6MoeLayout &) { return {}; }

SparseRowStoreOptions streamedTableRows(const FlintLayout &) { return {}; }

StreamedParts StreamedParts::loaded(const LoadedModel &model, bool kv) noexcept {
  const SparseRowStore *table = model.streamedTable();
  return {.experts = model.expertStore() != nullptr, .tableRowBytes = table ? table->table().rowBytes : 0, .kv = kv};
}

namespace {

// The target of `descriptor` in `root`, its images loaded into `images` as
// `options` says.
TargetWeights loadTarget(metal::MetalBackend &backend, WeightImages &images, const std::filesystem::path &root,
                         const ModelDescriptor &descriptor, const ModelLoadOptions &options) {
  // The weights that stream from their files read on the engine's readers.
  const ExpertStoreOptions experts{.memoryBytes = options.expertMemoryBytes,
                                   .floorBytes = options.expertFloorBytes,
                                   .floorShare = options.expertFloorShare,
                                   .readers = options.readers,
                                   .profile = expertProfileFor(descriptor, backend.capabilities().appleGpuFamily)};
  return std::visit(
      [&](const auto &layout) -> TargetWeights {
        const std::filesystem::path directory = root / "target";
        // A streamed table's store: its memory and readers here, the rows a
        // step stages and prefetches from the family.
        SparseRowStoreOptions table = streamedTableRows(layout);
        table.cacheBytes = options.streamedTableBytes;
        table.readers = options.readers;
        switch (descriptor.targetSource) {
        case TargetSource::Safetensors: {
          SafetensorsTargetLoader loader(backend, images, directory, safetensorsTargetPlan(layout), table, experts);
          return readTarget(backend, layout, std::ref(loader));
        }
        case TargetSource::Gguf: {
          GgufTargetLoader loader(backend, images, findTargetGgufs(directory), ggufTargetPlan(layout), table,
                                  experts);
          return readTarget(backend, layout, std::ref(loader));
        }
        }
        throw std::invalid_argument("unknown target source");
      },
      descriptor.target);
}

} // namespace

QwenTargetGeometry plannedTargetGeometry(metal::MetalBackend &backend, const std::filesystem::path &root,
                                         const ModelDescriptor &descriptor, uint64_t streamedTableBytes,
                                         std::shared_ptr<SsdReaders> readers) {
  if (!descriptor.valid()) throw std::invalid_argument("model descriptor is invalid");
  // Released before the first image, the images load reserved.
  WeightImages images(backend, descriptor.sourceIdentity);
  images.release();
  const TargetWeights target = loadTarget(backend, images, root, descriptor,
                                          {.streamedTableBytes = streamedTableBytes, .readers = std::move(readers)});
  return std::visit(
      [&](const auto &weights) { return qwenTargetGeometry(weights, descriptor.draft.targetLayerIds()); }, target);
}

LoadedModel loadModel(metal::MetalBackend &backend,
                              const std::filesystem::path &root,
                              const ModelDescriptor &descriptor,
                              const ModelLoadOptions &options) {
  LoadedModel result;
  result.descriptor = descriptor;
  if (!result.descriptor.valid())
    throw std::invalid_argument("model descriptor is invalid");
  result.images = std::make_shared<WeightImages>(backend, result.descriptor.sourceIdentity);
  WeightImages &images = *result.images;
  // Every source's metadata is checked before the first image is written:
  // the vision tower's and the draft's here, the target's by its loader.
  const auto vision = planVisionLoader(root, result.descriptor);
  DraftCheckpointLoader draft(backend, images, root / "draft", result.descriptor.draft);
  if (vision && visionOnDemand(descriptor)) {
    // Validate the tower and create stable views before the language
    // weights take up memory, then give back the tower's buffers.
    result.visionImages = std::make_shared<WeightImages>(backend, images.contentIdentity());
    result.vision = loadVisionWeights(backend, *result.visionImages, vision.get());
    result.onDemandVisionBytes = std::exchange(result.vision.actualAllocatedBytes, 0);
    result.visionImages->release();
  }
  result.target = loadTarget(backend, images, root, result.descriptor, options);
  result.draft = loadDFlashDraftWeights(backend, draft, result.descriptor.draft);
  if (!result.visionImages) result.vision = loadVisionWeights(backend, images, vision.get());

  std::vector<WeightFileRecord> records(result.targetFiles().begin(),
                                        result.targetFiles().end());
  records.insert(records.end(), result.draft.files.begin(),
                 result.draft.files.end());
  records.insert(records.end(), result.vision.files.begin(),
                 result.vision.files.end());
  result.manifestFingerprintSha256 = weightManifestFingerprint(records);
  requireCompatibleModel(result);
  return result;
}

std::string stepCostsKey(const LoadedModel &model, const kv::PageStorage &kvPages,
                         const QwenStateStorage &stateStorage, const ops::ExecutionPlans &operators,
                         const metal::MetalBackend &backend, std::string_view buildId) {
  // The macOS version and build, as the kernel names them.
  const auto kernel = [](const char *name) {
    std::array<char, 64> value{};
    size_t size = value.size();
    return sysctlbyname(name, value.data(), &size, nullptr, 0) ? std::string() : std::string(value.data());
  };
  const ExpertStoreStats experts = model.expertStore() ? model.expertStore()->stats() : ExpertStoreStats{};
  const SparseRowStore *table = model.streamedTable();
  return "verify budget step costs models " + model.manifestFingerprintSha256 + " kv " +
         std::string(kv::formatName(kvPages.layout().format)) + " state " +
         std::string(ops::formatName(stateStorage.layout().target.format)) + " int8 activations " +
         std::to_string(operators.linear().int8Activations() == ops::Int8Activations::On) + " experts " +
         std::to_string(experts.capBytes) + " floor " + std::to_string(experts.floorBytes) + " table " +
         std::to_string(table ? table->committedBytes() : 0) + " device " + backend.capabilities().deviceName +
         " macos " + kernel("kern.osproductversion") + " " + kernel("kern.osversion") + " build " +
         std::string(buildId) + " lanes ";
}

} // namespace splash::model
