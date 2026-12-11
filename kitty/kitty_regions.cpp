#include "kitty_format.h"

#include <limits>
#include <new>
#include <stdexcept>

namespace kitty {

Status Fp16Region::init(uint32_t channels, uint32_t heads, uint32_t capacity) {
    if (!channels || !heads || !capacity) return ERR_INVALID_ARG;
    const size_t max = std::numeric_limits<size_t>::max();
    if ((size_t)heads > max / capacity ||
        (size_t)channels > max / ((size_t)heads * capacity) ||
        (size_t)channels * heads * capacity > max / sizeof(uint16_t))
        return ERR_OVERFLOW;
    try {
        std::vector<uint16_t> data((size_t)channels * heads * capacity);
        std::vector<uint64_t> positions((size_t)heads * capacity);
        std::vector<uint8_t> valid((size_t)heads * capacity);
        data_.swap(data); positions_.swap(positions); valid_.swap(valid);
        channels_ = channels; heads_ = heads; capacity_ = capacity;
        begin_ = end_ = 0;
        return OK;
    } catch (const std::bad_alloc&) {
        return ERR_ALLOC_FAILED;
    } catch (const std::length_error&) {
        return ERR_OVERFLOW;
    }
}

Status Fp16Region::set_bounds(uint64_t begin, uint64_t end) {
    if (!capacity_ || end < begin || end - begin > capacity_) return ERR_INVALID_ARG;
    begin_ = begin; end_ = end;
    return OK;
}

Status Fp16Region::write(uint64_t position, uint32_t head, const uint16_t* values) {
    if (!values || head >= heads_ || position < begin_ || position >= end_)
        return ERR_INVALID_ARG;
    const size_t slot = (size_t)(position % capacity_);
    const size_t tag = (size_t)head * capacity_ + slot;
    for (uint32_t c = 0; c < channels_; ++c)
        data_[((size_t)c * heads_ + head) * capacity_ + slot] = values[c];
    positions_[tag] = position;
    valid_[tag] = 1;
    return OK;
}

Status Fp16Region::read(uint64_t position, uint32_t head, uint16_t* values) const {
    if (!values || head >= heads_ || position < begin_ || position >= end_)
        return ERR_INVALID_ARG;
    const size_t slot = (size_t)(position % capacity_);
    const size_t tag = (size_t)head * capacity_ + slot;
    if (!valid_[tag] || positions_[tag] != position) return ERR_INVALID_ARG;
    for (uint32_t c = 0; c < channels_; ++c)
        values[c] = data_[((size_t)c * heads_ + head) * capacity_ + slot];
    return OK;
}

} // namespace kitty
