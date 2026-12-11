# Kitty Vulkan synthetic test

The pack shader handles one page per dispatch and its descriptors must point to
that page. It does not derive a page or group index. Multi-page cache integration
needs a page index in the push constants or a statically bound page stride, plus
the corresponding multi-page dispatch and synchronization.

Kitty uses a nominal 128-element, 41-byte block solely for ggml sizing.
For a contiguous tensor with `ne[0] = 128`, both `nb[0]` and `nb[1]`
are 41. The actual data is page-major, not token-major: Kitty readers must
derive page and lane from the absolute token position, not from these strides.
Only whole groups may be packed; the incomplete tail remains FP16.
