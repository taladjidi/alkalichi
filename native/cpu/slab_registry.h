// The slabs of one library, by the id ak_slab_create hands out (host code, shared by the CPU, CUDA
// and Metal slabs).
#ifndef ALKALICHI_CPU_SLAB_REGISTRY_H
#define ALKALICHI_CPU_SLAB_REGISTRY_H

#include <cstddef>
#include <memory>
#include <mutex>
#include <utility>
#include <vector>

#include "alkalichi/backend.h"

// A slab is shared while a call holds it, so that ak_slab_destroy never frees one in use. Ids are
// never reused. Every public call takes the mutex once; the slab itself is released outside it.
template <class S> class SlabRegistry {
  public:
    // The slab with this id, or nullptr if unknown or destroyed.
    std::shared_ptr<S> find(ak_slab id) {
        std::lock_guard<std::mutex> lock(mutex_);
        return known(id) ? slabs_[static_cast<std::size_t>(id)] : nullptr;
    }

    // Registers the slab and returns its id.
    ak_slab add(std::shared_ptr<S> slab) {
        std::lock_guard<std::mutex> lock(mutex_);
        slabs_.push_back(std::move(slab));
        return static_cast<ak_slab>(slabs_.size() - 1);
    }

    // Drops the registry's reference (freed once no call holds it); false for an unknown id.
    bool remove(ak_slab id) {
        std::shared_ptr<S> dropped;
        {
            std::lock_guard<std::mutex> lock(mutex_);
            if (!known(id)) {
                return false;
            }
            dropped = std::move(slabs_[static_cast<std::size_t>(id)]);
        }
        return true;
    }

  private:
    bool known(ak_slab id) const {
        return id >= 0 && static_cast<std::size_t>(id) < slabs_.size() &&
               slabs_[static_cast<std::size_t>(id)] != nullptr;
    }

    std::mutex mutex_;
    std::vector<std::shared_ptr<S>> slabs_;
};

#endif // ALKALICHI_CPU_SLAB_REGISTRY_H
