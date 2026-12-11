//! Image decoders and image utilities for multimodal inference.
//!
//! Supports PNG files with RGB (color_type 2) and RGBA (color_type 6) at
//! 8-bit depth. Ancillary chunks are ignored. Also parses uncompressed binary
//! PPM (P6) via `decodePpm`. JPEG files are detected and rejected with a
//! helpful error message.
//!
//! Decompression uses `std.compress.flate.Decompress` with the zlib container.
//! Scanline filters (None, Sub, Up, Average, Paeth) are reconstructed in-place.

const std = @import("std");
const Io = std.Io;
const Allocator = std.mem.Allocator;

// ── Constants ───────────────────────────────────────────────────

/// PNG file signature (8 bytes).
const png_signature = [8]u8{ 0x89, 'P', 'N', 'G', '\r', '\n', 0x1a, '\n' };

/// Maximum image file size to load (64 MB).
pub const max_file_size: usize = 64 * 1024 * 1024;

/// Cap IHDR width/height before decompress (CWE-409 zip/PNG bombs via tiny IDAT).
const max_image_dimension: u32 = 4096;

/// Maximum decompressed scanline data (~4096^2 RGBA + filter bytes, with margin).
const max_decompressed_size: usize = 50 * 1024 * 1024;

/// Number of channels in output RGB pixels.
const rgb_channels: usize = 3;

/// Number of channels in RGBA pixels.
const rgba_channels: usize = 4;

/// Supported PNG bit depth.
const supported_bit_depth: u8 = 8;

/// PNG color type: RGB (no alpha).
const color_type_rgb: u8 = 2;

/// PNG color type: RGBA (with alpha).
const color_type_rgba: u8 = 6;

/// IHDR chunk type identifier.
const chunk_ihdr: [4]u8 = "IHDR".*;

/// IDAT chunk type identifier.
const chunk_idat: [4]u8 = "IDAT".*;

/// IEND chunk type identifier.
const chunk_iend: [4]u8 = "IEND".*;

/// JPEG magic bytes (SOI marker).
const jpeg_magic = [2]u8{ 0xFF, 0xD8 };

/// PPM P6 magic bytes.
const ppm_magic = [2]u8{ 'P', '6' };

// ── Public types ────────────────────────────────────────────────

/// Decoded PNG image with RGB pixel data. Caller owns and must call `deinit()`.
pub const PngImage = struct {
    /// Raw RGB pixel data in row-major order: [width * height * 3] u8.
    pixels: []u8,
    /// Image width in pixels.
    width: u32,
    /// Image height in pixels.
    height: u32,
    /// Allocator used for the pixel buffer, needed by `deinit()`.
    allocator: Allocator,

    /// Free pixel buffer (zeroed first to avoid lingering image data in freelist).
    pub fn deinit(self: *PngImage) void {
        @memset(self.pixels, 0);
        self.allocator.free(self.pixels);
        self.pixels = &.{};
    }
};

/// Errors returned by PNG decoding and image operations.
pub const ImageError = error{
    InvalidPngSignature,
    UnsupportedColorType,
    UnsupportedBitDepth,
    UnsupportedInterlace,
    MissingIhdr,
    InvalidIhdr,
    NoImageData,
    InvalidFilter,
    InvalidImageFormat,
    InvalidImageSize,
    DecompressionFailed,
    JpegNotSupported,
    OutOfMemory,
};

// ── PNG decoding ────────────────────────────────────────────────

/// Decode a PNG file from raw bytes to RGB pixels.
///
/// Supports color types RGB (2) and RGBA (6) at 8-bit depth.
/// RGBA images are converted to RGB by discarding the alpha channel.
/// Caller owns the returned PngImage and must call deinit() to free.
///
/// Parameters:
///   - allocator: Memory allocator for output pixel buffer and temporaries.
///   - data: Raw PNG file bytes (must start with PNG signature).
///
/// Returns: PngImage with RGB pixel data, or ImageError on failure.
pub fn decodePng(allocator: Allocator, data: []const u8) ImageError!PngImage {
    if (data.len < png_signature.len) return error.InvalidPngSignature;
    if (!std.mem.eql(u8, data[0..png_signature.len], &png_signature)) return error.InvalidPngSignature;

    var pos: usize = png_signature.len;
    const ihdr = readChunk(data, &pos) orelse return error.MissingIhdr;
    if (!std.mem.eql(u8, &ihdr.chunk_type, &chunk_ihdr)) return error.MissingIhdr;
    if (ihdr.chunk_data.len < 13) return error.InvalidIhdr;

    const width = readU32Be(ihdr.chunk_data[0..4]);
    const height = readU32Be(ihdr.chunk_data[4..8]);
    const bit_depth = ihdr.chunk_data[8];
    const color_type = ihdr.chunk_data[9];
    // ihdr.chunk_data[10] = compression method (must be 0)
    // ihdr.chunk_data[11] = filter method (must be 0)
    const interlace = ihdr.chunk_data[12];

    if (bit_depth != supported_bit_depth) return error.UnsupportedBitDepth;
    if (color_type != color_type_rgb and color_type != color_type_rgba) return error.UnsupportedColorType;
    if (interlace != 0) return error.UnsupportedInterlace;
    if (width == 0 or height == 0) return error.InvalidIhdr;
    if (width > max_image_dimension or height > max_image_dimension) return error.InvalidImageSize;

    const bpp: usize = if (color_type == color_type_rgba) rgba_channels else rgb_channels;

    const h: usize = height;
    const w: usize = width;
    const scanline_len = std.math.mul(usize, w, bpp) catch return error.InvalidImageSize;
    const raw_size = std.math.mul(usize, h, std.math.add(usize, 1, scanline_len) catch
        return error.InvalidImageSize) catch return error.InvalidImageSize;

    if (raw_size > max_decompressed_size) return error.InvalidImageSize;

    var idat_chunks: std.ArrayList([]const u8) = .empty;
    defer idat_chunks.deinit(allocator);

    while (pos < data.len) {
        const chunk = readChunk(data, &pos) orelse break;
        if (std.mem.eql(u8, &chunk.chunk_type, &chunk_idat)) {
            idat_chunks.append(allocator, chunk.chunk_data) catch return error.OutOfMemory;
        } else if (std.mem.eql(u8, &chunk.chunk_type, &chunk_iend)) {
            break;
        }
        // Skip ancillary chunks (tEXt, pHYs, etc.)
    }

    if (idat_chunks.items.len == 0) return error.NoImageData;

    // Deflate never expands by more than a few percent, so compressed data
    // far past the expected output is a bomb: refuse it before allocating,
    // not after the decompressor has consumed it.
    var total_idat_size: usize = 0;
    for (idat_chunks.items) |chunk_data| {
        total_idat_size = std.math.add(usize, total_idat_size, chunk_data.len) catch return error.InvalidImageSize;
    }
    if (total_idat_size > raw_size + raw_size / 16 + 64) return error.InvalidImageSize;

    const idat_buf = allocator.alloc(u8, total_idat_size) catch return error.OutOfMemory;
    defer allocator.free(idat_buf);
    {
        var offset: usize = 0;
        for (idat_chunks.items) |chunk_data| {
            @memcpy(idat_buf[offset..][0..chunk_data.len], chunk_data);
            offset += chunk_data.len;
        }
    }

    const decompressed = decompressZlib(allocator, idat_buf, raw_size) catch return error.DecompressionFailed;
    defer allocator.free(decompressed);

    if (decompressed.len < raw_size) return error.InvalidImageSize;

    unfilterScanlines(decompressed, w, h, bpp) catch return error.InvalidFilter;

    const pixel_count = std.math.mul(usize, w, h) catch return error.InvalidImageSize;
    const rgb_size = std.math.mul(usize, pixel_count, rgb_channels) catch return error.InvalidImageSize;
    const pixels = allocator.alloc(u8, rgb_size) catch return error.OutOfMemory;
    errdefer allocator.free(pixels);

    if (color_type == color_type_rgba) {
        // RGBA -> RGB: copy R, G, B; skip A
        for (0..h) |y| {
            const src_row = decompressed[y * (1 + scanline_len) + 1 ..][0..scanline_len];
            const dst_row = pixels[y * w * rgb_channels ..][0 .. w * rgb_channels];
            for (0..w) |x| {
                dst_row[x * rgb_channels + 0] = src_row[x * rgba_channels + 0];
                dst_row[x * rgb_channels + 1] = src_row[x * rgba_channels + 1];
                dst_row[x * rgb_channels + 2] = src_row[x * rgba_channels + 2];
            }
        }
    } else {
        // RGB: copy directly (skip filter byte per row)
        for (0..h) |y| {
            const src_row = decompressed[y * (1 + scanline_len) + 1 ..][0..scanline_len];
            const dst_row = pixels[y * w * rgb_channels ..][0 .. w * rgb_channels];
            @memcpy(dst_row, src_row);
        }
    }

    return .{
        .pixels = pixels,
        .width = width,
        .height = height,
        .allocator = allocator,
    };
}

/// Decoded PPM P6 image, pixels are a borrowed slice into the input buffer.
pub const PpmImage = struct {
    /// Raw RGB pixel data (slice of the input buffer, not separately allocated).
    pixels: []const u8,
    /// Image width in pixels.
    width: u32,
    /// Image height in pixels.
    height: u32,
};

/// PPM P6 header fields, with the offset where the RGB bytes start.
const PpmHeader = struct { width: u32, height: u32, data_start: usize };
/// Bytes of a PPM file `getImageDimensions` reads to find the header.
const ppm_header_max_bytes = 256;

/// Parse a PPM P6 header ("P6", optional '#' comments, width, height,
/// maxval, one whitespace byte). Shared by `decodePpm` and `getImageDimensions`.
fn parsePpmHeader(data: []const u8) ImageError!PpmHeader {
    if (data.len < 3) return error.InvalidImageFormat;
    if (data[0] != 'P' or data[1] != '6') return error.InvalidImageFormat;
    var pos: usize = 2;

    while (pos < data.len and (data[pos] == '\n' or data[pos] == '\r' or data[pos] == ' ')) : (pos += 1) {}

    const readToken = struct {
        fn call(d: []const u8, start: *usize) ?[]const u8 {
            var p = start.*;
            while (p < d.len) {
                while (p < d.len and (d[p] == ' ' or d[p] == '\t' or d[p] == '\n' or d[p] == '\r')) : (p += 1) {}
                if (p >= d.len) return null;
                if (d[p] == '#') {
                    while (p < d.len and d[p] != '\n') : (p += 1) {}
                    continue;
                }
                const tok_start = p;
                while (p < d.len and d[p] != ' ' and d[p] != '\t' and d[p] != '\n' and d[p] != '\r') : (p += 1) {}
                start.* = p;
                return d[tok_start..p];
            }
            return null;
        }
    }.call;

    const w_str = readToken(data, &pos) orelse return error.InvalidImageFormat;
    const width = std.fmt.parseInt(u32, w_str, 10) catch return error.InvalidImageFormat;
    const h_str = readToken(data, &pos) orelse return error.InvalidImageFormat;
    const height = std.fmt.parseInt(u32, h_str, 10) catch return error.InvalidImageFormat;
    const max_str = readToken(data, &pos) orelse return error.InvalidImageFormat;
    const maxval = std.fmt.parseInt(u32, max_str, 10) catch return error.InvalidImageFormat;
    // Above 255 each sample is two bytes, which the one-byte read below would misparse.
    if (maxval == 0 or maxval > std.math.maxInt(u8)) return error.InvalidImageFormat;

    if (width == 0 or height == 0) return error.InvalidImageFormat;
    if (width > max_image_dimension or height > max_image_dimension) return error.InvalidImageSize;

    if (pos < data.len) pos += 1;
    return .{ .width = width, .height = height, .data_start = pos };
}

/// Parse a PPM P6 image from raw bytes.
///
/// PPM P6 format: "P6" magic, optional '#' comments, width/height/maxval
/// header, then width * height * 3 raw RGB bytes.
///
/// Returns a PpmImage whose `pixels` field borrows from `data` (no allocation).
pub fn decodePpm(data: []const u8) ImageError!PpmImage {
    const hdr = try parsePpmHeader(data);
    const src_pixels: usize = std.math.mul(usize, std.math.mul(usize, @as(usize, hdr.width), hdr.height) catch
        return error.InvalidImageSize, rgb_channels) catch return error.InvalidImageSize;
    // Checked add: a raw sum wraps on 32-bit usize and passes the bound.
    const needed = std.math.add(usize, hdr.data_start, src_pixels) catch return error.InvalidImageSize;
    if (needed > data.len) return error.InvalidImageSize;

    return .{
        .pixels = data[hdr.data_start..][0..src_pixels],
        .width = hdr.width,
        .height = hdr.height,
    };
}

/// Detect image format from magic bytes and return a descriptive tag.
///
/// Returns .png, .ppm, .jpeg, or .unknown based on the file header.
pub const ImageFormat = enum { png, ppm, jpeg, unknown };

/// Detect image format from the first few bytes of file data.
pub fn detectFormat(data: []const u8) ImageFormat {
    if (data.len >= png_signature.len and std.mem.eql(u8, data[0..png_signature.len], &png_signature)) return .png;
    if (data.len >= ppm_magic.len and std.mem.eql(u8, data[0..ppm_magic.len], &ppm_magic)) return .ppm;
    if (data.len >= jpeg_magic.len and std.mem.eql(u8, data[0..jpeg_magic.len], &jpeg_magic)) return .jpeg;
    return .unknown;
}

/// Image dimensions (width × height).
pub const ImageDims = struct {
    /// Image width in pixels.
    width: u32,
    /// Image height in pixels.
    height: u32,
};

/// Read image dimensions from a file without full decoding.
/// Supports PNG (reads IHDR) and PPM (reads header).
pub fn getImageDimensions(io: Io, path: []const u8) !ImageDims {
    const file = try Io.Dir.cwd().openFile(io, path, .{});
    defer file.close(io);
    var header: [32]u8 = undefined;
    const n = try file.readPositionalAll(io, &header, 0);
    if (n < 24) return error.InvalidImageSize;

    if (std.mem.eql(u8, header[0..png_signature.len], &png_signature)) {
        // PNG: IHDR chunk starts at offset 8 (4 len + 4 type), width/height at offset 16/20 (big-endian u32)
        const w = std.mem.readInt(u32, header[16..20], .big);
        const h = std.mem.readInt(u32, header[20..24], .big);
        // Same bound the decoders enforce (PPM via parsePpmHeader, PNG in
        // decodePng): this probe feeds a rounding multiply at the caller, so
        // an unbounded IHDR must not survive it.
        if (w == 0 or h == 0 or w > max_image_dimension or h > max_image_dimension) return error.InvalidImageSize;
        return .{ .width = w, .height = h };
    }
    if (std.mem.eql(u8, header[0..ppm_magic.len], &ppm_magic)) {
        var hdr_buf: [ppm_header_max_bytes]u8 = undefined;
        const hdr_n = try file.readPositionalAll(io, &hdr_buf, 0);
        const hdr = parsePpmHeader(hdr_buf[0..hdr_n]) catch return error.InvalidImageSize;
        return .{ .width = hdr.width, .height = hdr.height };
    }
    return error.InvalidImageSize;
}

/// Resize an image using bilinear interpolation.
///
/// Parameters:
///   - allocator: Memory allocator for the output buffer.
///   - src: Source RGB pixel data [src_w * src_h * 3].
///   - src_w: Source image width.
///   - src_h: Source image height.
///   - dst_w: Target width.
///   - dst_h: Target height.
///
/// Returns: [dst_w * dst_h * 3] u8 with resized RGB pixels. Caller owns.
pub fn resize(allocator: Allocator, src: []const u8, src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) ![]u8 {
    if (dst_w == 0 or dst_h == 0 or src_w == 0 or src_h == 0) return error.InvalidImageSize;
    const dw: usize = dst_w;
    const dh: usize = dst_h;
    const sw: usize = src_w;
    const sh: usize = src_h;
    const src_needed = std.math.mul(usize, std.math.mul(usize, sw, sh) catch return error.InvalidImageSize, rgb_channels) catch
        return error.InvalidImageSize;
    if (src.len < src_needed) return error.InvalidImageSize;
    const out_size = std.math.mul(usize, std.math.mul(usize, dw, dh) catch return error.InvalidImageSize, rgb_channels) catch return error.InvalidImageSize;
    if (out_size > max_decompressed_size) return error.InvalidImageSize;
    const out = try allocator.alloc(u8, out_size);
    errdefer allocator.free(out);

    // Bilinear interpolation, scale factors hoisted out of pixel loops
    const scale_y: f64 = @as(f64, @floatFromInt(sh)) / @as(f64, @floatFromInt(dh));
    const scale_x: f64 = @as(f64, @floatFromInt(sw)) / @as(f64, @floatFromInt(dw));
    for (0..dh) |dy| {
        // Clamp the source coordinate to the valid range before splitting
        // into tap + fraction: sampling outside [0, sh-1] with a negative
        // fraction extrapolates (e.g. rows 100,200 upscaled 2x gave 75 at
        // the top edge instead of the edge value 100).
        const sy_f: f64 = std.math.clamp((@as(f64, @floatFromInt(dy)) + 0.5) * scale_y - 0.5, 0.0, @as(f64, @floatFromInt(sh - 1)));
        const sy0: usize = @intFromFloat(@floor(sy_f));
        const sy1: usize = @min(sy0 + 1, sh - 1);
        const fy: f64 = sy_f - @as(f64, @floatFromInt(sy0));

        for (0..dw) |dx| {
            const sx_f: f64 = std.math.clamp((@as(f64, @floatFromInt(dx)) + 0.5) * scale_x - 0.5, 0.0, @as(f64, @floatFromInt(sw - 1)));
            const sx0: usize = @intFromFloat(@floor(sx_f));
            const sx1: usize = @min(sx0 + 1, sw - 1);
            const fx: f64 = sx_f - @as(f64, @floatFromInt(sx0));

            const dst_idx = (dy * dw + dx) * rgb_channels;

            inline for (0..rgb_channels) |c| {
                const tl: f64 = @floatFromInt(src[(sy0 * sw + sx0) * rgb_channels + c]);
                const tr: f64 = @floatFromInt(src[(sy0 * sw + sx1) * rgb_channels + c]);
                const bl: f64 = @floatFromInt(src[(sy1 * sw + sx0) * rgb_channels + c]);
                const br: f64 = @floatFromInt(src[(sy1 * sw + sx1) * rgb_channels + c]);

                const top = tl * (1.0 - fx) + tr * fx;
                const bot = bl * (1.0 - fx) + br * fx;
                const val = top * (1.0 - fy) + bot * fy;

                out[dst_idx + c] = @intFromFloat(@floor(std.math.clamp(val + 0.5, 0.0, 255.0)));
            }
        }
    }

    return out;
}

// ── Internal helpers ────────────────────────────────────────────

const Chunk = struct {
    chunk_type: [4]u8,
    chunk_data: []const u8,
};

/// Read a PNG chunk at the given position. Advances pos past the chunk.
/// Returns null if insufficient data remains.
fn readChunk(data: []const u8, pos: *usize) ?Chunk {
    if (pos.* + 8 > data.len) return null;
    const length = readU32Be(data[pos.*..][0..4]);
    const chunk_type = data[pos.* + 4 ..][0..4].*;
    pos.* += 8;

    const end = std.math.add(usize, pos.*, length) catch return null;
    if (end > data.len) return null;
    const chunk_data = data[pos.*..][0..length];
    pos.* += length;

    // Skip CRC (4 bytes)
    if (pos.* + 4 > data.len) return null;
    pos.* += 4;

    return .{
        .chunk_type = chunk_type,
        .chunk_data = chunk_data,
    };
}

/// Read a big-endian u32 from a 4-byte slice.
inline fn readU32Be(b: *const [4]u8) u32 {
    return std.mem.readInt(u32, b, .big);
}

/// Decompress zlib-wrapped data using std.compress.flate.Decompress.
///
/// Allocates and returns the decompressed output buffer.
fn decompressZlib(allocator: Allocator, compressed: []const u8, expected_size: usize) ![]u8 {
    if (expected_size > max_decompressed_size) return error.DecompressionFailed;
    var reader: std.Io.Reader = .fixed(compressed);

    var window_buf: [std.compress.flate.max_window_len]u8 = undefined;
    var decompress = std.compress.flate.Decompress.init(&reader, .zlib, &window_buf);

    const cap = std.math.add(usize, expected_size, 1) catch return error.DecompressionFailed;
    const buf = try allocator.alloc(u8, cap);
    errdefer allocator.free(buf);
    var writer: std.Io.Writer = .fixed(buf);

    _ = decompress.reader.streamRemaining(&writer) catch |err| {
        std.log.warn("PNG zlib decompression failed: {t}", .{err});
        return error.DecompressionFailed;
    };

    if (writer.end != expected_size) return error.DecompressionFailed;
    // The extra byte only detects overlong streams; drop it.
    return allocator.realloc(buf, expected_size);
}

/// Reconstruct filtered scanlines in-place.
///
/// Each scanline has a 1-byte filter type prefix followed by the raw
/// filtered data. After unfiltering, the data bytes are the actual
/// pixel values (the filter bytes remain but are skipped during extraction).
fn unfilterScanlines(data: []u8, width: usize, height: usize, bpp: usize) !void {
    const row_len = std.math.mul(usize, width, bpp) catch return error.InvalidImageSize;
    const stride = std.math.add(usize, 1, row_len) catch return error.InvalidImageSize;

    for (0..height) |y| {
        const row_start = y * stride;
        const filter_type = data[row_start];
        const row = data[row_start + 1 ..][0 .. width * bpp];

        switch (filter_type) {
            0 => {}, // None, no reconstruction needed
            1 => {
                // Sub: recon[i] = raw[i] + recon[i - bpp]
                for (bpp..row.len) |i| {
                    row[i] = row[i] +% row[i - bpp];
                }
            },
            2 => {
                // Up: recon[i] = raw[i] + prior_row[i]
                if (y > 0) {
                    const prior = data[(y - 1) * stride + 1 ..][0 .. width * bpp];
                    for (0..row.len) |i| {
                        row[i] = row[i] +% prior[i];
                    }
                }
                // First row: prior is all zeros, so no-op
            },
            3 => {
                // Average: recon[i] = raw[i] + floor((recon[i-bpp] + prior_row[i]) / 2)
                const prior = if (y > 0) data[(y - 1) * stride + 1 ..][0 .. width * bpp] else null;
                for (0..row.len) |i| {
                    const a: u16 = if (i >= bpp) row[i - bpp] else 0;
                    const b: u16 = if (prior) |p| p[i] else 0;
                    row[i] = row[i] +% @as(u8, @intCast((a + b) / 2));
                }
            },
            4 => {
                // Paeth: recon[i] = raw[i] + PaethPredictor(a, b, c)
                const prior = if (y > 0) data[(y - 1) * stride + 1 ..][0 .. width * bpp] else null;
                for (0..row.len) |i| {
                    const a: i16 = if (i >= bpp) @intCast(row[i - bpp]) else 0;
                    const b: i16 = if (prior) |p| @intCast(p[i]) else 0;
                    const c: i16 = if (i >= bpp) if (prior) |p| @as(i16, @intCast(p[i - bpp])) else 0 else 0;
                    row[i] = row[i] +% paethPredictor(a, b, c);
                }
            },
            else => return error.InvalidFilter,
        }
    }
}

/// Paeth predictor function per PNG specification.
///
/// Parameters a, b, c are the left, above, and upper-left neighbor pixels.
/// Returns the neighbor value closest to the linear predictor p = a + b - c.
inline fn paethPredictor(a: i16, b: i16, c: i16) u8 {
    const p = a + b - c;
    const pa = @abs(p - a);
    const pb = @abs(p - b);
    const pc = @abs(p - c);
    if (pa <= pb and pa <= pc) return @intCast(a);
    if (pb <= pc) return @intCast(b);
    return @intCast(c);
}

// ── Tests ───────────────────────────────────────────────────────

test "detectFormat identifies PNG" {
    const png_data = png_signature ++ [_]u8{ 0, 0, 0, 0 };
    try std.testing.expectEqual(ImageFormat.png, detectFormat(&png_data));
}

test "detectFormat identifies JPEG" {
    const jpeg_data = [_]u8{ 0xFF, 0xD8, 0xFF, 0xE0 };
    try std.testing.expectEqual(ImageFormat.jpeg, detectFormat(&jpeg_data));
}

test "detectFormat identifies PPM" {
    const ppm_data = [_]u8{ 'P', '6', '\n' };
    try std.testing.expectEqual(ImageFormat.ppm, detectFormat(&ppm_data));
}

test "detectFormat returns unknown for random data" {
    const data = [_]u8{ 0x00, 0x01, 0x02, 0x03 };
    try std.testing.expectEqual(ImageFormat.unknown, detectFormat(&data));
}

test "decodePng rejects invalid signature" {
    const data = [_]u8{ 0, 1, 2, 3, 4, 5, 6, 7 };
    try std.testing.expectError(error.InvalidPngSignature, decodePng(std.testing.allocator, &data));
}

test "decodePng rejects too-short data" {
    const data = [_]u8{ 0x89, 'P', 'N' };
    try std.testing.expectError(error.InvalidPngSignature, decodePng(std.testing.allocator, &data));
}

test "decodePng rejects oversized IHDR dimensions" {
    // Minimal PNG: signature + IHDR claiming 10000x10000 (over max_image_dimension).
    var buf: [8 + 8 + 13 + 4]u8 = undefined;
    @memcpy(buf[0..8], &png_signature);
    // length = 13
    buf[8] = 0;
    buf[9] = 0;
    buf[10] = 0;
    buf[11] = 13;
    @memcpy(buf[12..16], &chunk_ihdr);
    // width = 10000
    buf[16] = 0;
    buf[17] = 0;
    buf[18] = 0x27;
    buf[19] = 0x10;
    // height = 10000
    buf[20] = 0;
    buf[21] = 0;
    buf[22] = 0x27;
    buf[23] = 0x10;
    buf[24] = 8; // bit depth
    buf[25] = 2; // RGB
    buf[26] = 0;
    buf[27] = 0;
    buf[28] = 0; // no interlace
    // CRC placeholder (decoder does not validate CRC before dimension check)
    @memset(buf[29..33], 0);
    try std.testing.expectError(error.InvalidImageSize, decodePng(std.testing.allocator, &buf));
}

test "paethPredictor basic cases" {
    // All zeros -> 0
    try std.testing.expectEqual(@as(u8, 0), paethPredictor(0, 0, 0));
    // a=10, b=0, c=0 -> closest to a
    try std.testing.expectEqual(@as(u8, 10), paethPredictor(10, 0, 0));
    // a=0, b=10, c=0 -> closest to b
    try std.testing.expectEqual(@as(u8, 10), paethPredictor(0, 10, 0));
    // a=10, b=10, c=10 -> p=10, all equal distance, returns a
    try std.testing.expectEqual(@as(u8, 10), paethPredictor(10, 10, 10));
}

test "resize 2x2 to 1x1 averages pixels" {
    const allocator = std.testing.allocator;
    // 2x2 image: red, green, blue, white
    const src = [_]u8{
        255, 0, 0, // red
        0, 255, 0, // green
        0, 0, 255, // blue
        255, 255, 255, // white
    };
    const result = try resize(allocator, &src, 2, 2, 1, 1);
    defer allocator.free(result);
    // With bilinear interpolation at center, should average all 4 pixels
    try std.testing.expectEqual(@as(usize, 3), result.len);
    // Bilinear at (0.5, 0.5) with equal weights → each channel ≈ (255+0+0+255)/4 ≈ 127
    try std.testing.expectApproxEqAbs(@as(f32, 127.5), @as(f32, @floatFromInt(result[0])), 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 127.5), @as(f32, @floatFromInt(result[1])), 2.0);
    try std.testing.expectApproxEqAbs(@as(f32, 127.5), @as(f32, @floatFromInt(result[2])), 2.0);
}

test "resize upscale clamps outside taps to the edge pixel" {
    // 2x2 -> 4x4: the corner destination centers fall outside the source
    // grid (sy_f = -0.25). Extrapolating gives 100*1.25 - 200*0.25 = 75 at
    // the top edge instead of the edge value 100; clamping keeps 100.
    const allocator = std.testing.allocator;
    const src = [_]u8{
        100, 100, 100,
        200, 200, 200,
        200, 200, 200,
        100, 100, 100,
    };
    const result = try resize(allocator, &src, 2, 2, 4, 4);
    defer allocator.free(result);
    // Corners reproduce the nearest source pixel, clamped to the edge:
    // (0,0)=100, (3,0)=200, (0,3)=200, (3,3)=100. Without the clamp the
    // top-left corner extrapolated to 75 instead of 100.
    try std.testing.expectEqual(@as(u8, 100), result[0 * 3]);
    try std.testing.expectEqual(@as(u8, 200), result[3 * 3]);
    try std.testing.expectEqual(@as(u8, 200), result[12 * 3]);
    try std.testing.expectEqual(@as(u8, 100), result[15 * 3]);
    // Interior still interpolates: pixel (1,1) blends all four source
    // pixels at (0.25,0.25): 0.5625*100 + 0.1875*200 + 0.1875*200 + 0.0625*100
    // = 137.5, rounded to 138.
    try std.testing.expectEqual(@as(u8, 138), result[(1 * 4 + 1) * 3]);
}

test "resize identity (same dimensions)" {
    const allocator = std.testing.allocator;
    const src = [_]u8{ 100, 150, 200, 50, 75, 100, 200, 100, 50, 25, 30, 35 };
    const result = try resize(allocator, &src, 2, 2, 2, 2);
    defer allocator.free(result);
    // Same dimensions: bilinear at exact grid points produces identical output
    try std.testing.expectEqual(@as(usize, 12), result.len);
    for (0..12) |i| {
        try std.testing.expectEqual(src[i], result[i]);
    }
}

test "unfilterScanlines None filter" {
    // 2x1 RGB image with None filter
    var data = [_]u8{
        0, // filter=None
        10,
        20,
        30,
        40,
        50,
        60,
    };
    try unfilterScanlines(&data, 2, 1, 3);
    // None filter: data unchanged
    try std.testing.expectEqualSlices(u8, &[_]u8{ 10, 20, 30, 40, 50, 60 }, data[1..]);
}

test "unfilterScanlines Sub filter" {
    // 2x1 RGB image with Sub filter
    // Sub: recon[i] = raw[i] + recon[i - bpp]
    // For bpp=3: first 3 bytes unchanged, next 3 add previous pixel
    var data = [_]u8{
        1, // filter=Sub
        10,
        20,
        30,
        5,
        5,
        5,
    };
    try unfilterScanlines(&data, 2, 1, 3);
    // First pixel: 10, 20, 30 (unchanged)
    // Second pixel: 5+10=15, 5+20=25, 5+30=35
    try std.testing.expectEqualSlices(u8, &[_]u8{ 10, 20, 30, 15, 25, 35 }, data[1..]);
}

test "unfilterScanlines Up filter" {
    // 2x1 image, 2 rows, Up filter
    var data = [_]u8{
        0, // filter=None (first row)
        10, 20, 30, // first row pixels
        2, // filter=Up (second row)
        5, 10, 15, // second row raw
    };
    try unfilterScanlines(&data, 1, 2, 3);
    // First row: unchanged (10, 20, 30)
    // Second row: 5+10=15, 10+20=30, 15+30=45
    try std.testing.expectEqualSlices(u8, &[_]u8{ 15, 30, 45 }, data[5..8]);
}

test "unfilterScanlines Average filter" {
    // 1x2 RGB image, row 0=None, row 1=Average
    var data = [_]u8{
        0, // filter=None (first row)
        10, 20, 30, // first row pixels
        3, // filter=Average (second row)
        4, 6, 8, // second row raw
    };
    try unfilterScanlines(&data, 1, 2, 3);
    // First row: unchanged
    // Second row: i < bpp so a=0, b=prior[i]
    //   4 + floor((0 + 10) / 2) = 4 + 5 = 9
    //   6 + floor((0 + 20) / 2) = 6 + 10 = 16
    //   8 + floor((0 + 30) / 2) = 8 + 15 = 23
    try std.testing.expectEqualSlices(u8, &[_]u8{ 9, 16, 23 }, data[5..8]);
}

test "unfilterScanlines Paeth filter" {
    // 2x2 RGB image, row 0=None, row 1=Paeth (exercises left+above+upper-left)
    var data = [_]u8{
        0, // filter=None (first row)
        10, 20, 30, 40, 50, 60, // first row: pixel0=[10,20,30], pixel1=[40,50,60]
        4, // filter=Paeth (second row)
        5, 3, 2, 1, 2, 3, // second row raw
    };
    try unfilterScanlines(&data, 2, 2, 3);
    // First row: unchanged
    // Second row, first pixel (i < bpp): a=0, b=prior[i], c=0
    //   paeth(0,10,0): p=10, pa=10, pb=0, pc=10 → b=10 → 5+10=15
    //   paeth(0,20,0): p=20, pa=20, pb=0, pc=20 → b=20 → 3+20=23
    //   paeth(0,30,0): p=30, pa=30, pb=0, pc=30 → b=30 → 2+30=32
    // Second row, second pixel (i >= bpp): a=recon[i-3], b=prior[i], c=prior[i-3]
    //   paeth(15,40,10): p=45, pa=30, pb=5, pc=35 → b=40 → 1+40=41
    //   paeth(23,50,20): p=53, pa=30, pb=3, pc=33 → b=50 → 2+50=52
    //   paeth(32,60,30): p=62, pa=30, pb=2, pc=32 → b=60 → 3+60=63
    try std.testing.expectEqualSlices(u8, &[_]u8{ 15, 23, 32, 41, 52, 63 }, data[8..14]);
}

test "fuzz: all image functions" {
    try std.testing.fuzz({}, struct {
        fn f(_: void, smith: *std.testing.Smith) !void {
            const allocator = std.testing.allocator;

            // --- pub const max_file_size ---
            try std.testing.expect(max_file_size > 0);

            // --- pub types: PngImage, PpmImage, ImageDims, ImageFormat, ImageError ---
            comptime {
                _ = PngImage;
                _ = PpmImage;
                _ = ImageDims;
                _ = ImageFormat;
                _ = ImageError;
            }

            // --- pub fn detectFormat ---
            {
                var buf: [16]u8 = undefined;
                for (&buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i));
                const fmt = detectFormat(&buf);
                _ = @backingInt(fmt); // valid enum
            }

            // --- pub fn decodePng (structure-aware: valid sig + IHDR, mutated body) ---
            // Random bytes almost never pass the PNG signature check, so build a
            // minimal PNG-shaped buffer that reaches chunk parsing / zlib / unfilter.
            {
                var buf: [512]u8 = undefined;
                for (&buf, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i +| 100));
                @memcpy(buf[0..png_signature.len], &png_signature);
                // IHDR: length=13, type=IHDR, 13-byte payload, 4-byte CRC
                std.mem.writeInt(u32, buf[8..12], 13, .big);
                @memcpy(buf[12..16], &chunk_ihdr);
                const w: u32 = @as(u32, smith.valueWithHash(u8, 120) % 4) + 1; // 1..4
                const h: u32 = @as(u32, smith.valueWithHash(u8, 121) % 4) + 1; // 1..4
                std.mem.writeInt(u32, buf[16..20], w, .big);
                std.mem.writeInt(u32, buf[20..24], h, .big);
                buf[24] = supported_bit_depth; // bit depth
                buf[25] = if (smith.valueWithHash(u8, 122) & 1 == 0) color_type_rgb else color_type_rgba;
                buf[26] = 0; // compression
                buf[27] = 0; // filter
                buf[28] = 0; // interlace
                // CRC left as fuzz bytes. Optionally plant an IDAT + IEND skeleton.
                if (smith.valueWithHash(u8, 123) & 1 == 0) {
                    const idat_off: usize = 33; // after IHDR CRC
                    const idat_len: u32 = @as(u32, smith.valueWithHash(u8, 124) % 64) + 1;
                    if (idat_off + 12 + idat_len + 12 <= buf.len) {
                        std.mem.writeInt(u32, buf[idat_off..][0..4], idat_len, .big);
                        @memcpy(buf[idat_off + 4 ..][0..4], &chunk_idat);
                        const iend_off = idat_off + 8 + idat_len + 4;
                        std.mem.writeInt(u32, buf[iend_off..][0..4], 0, .big);
                        @memcpy(buf[iend_off + 4 ..][0..4], &chunk_iend);
                    }
                }
                var img = decodePng(allocator, &buf) catch {
                    // Also exercise fully-random buffers for signature rejection path
                    var junk: [64]u8 = undefined;
                    for (&junk, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i +| 150));
                    _ = decodePng(allocator, &junk) catch {};
                    return;
                };
                defer img.deinit();
                try std.testing.expect(img.width > 0);
                try std.testing.expect(img.height > 0);
                try std.testing.expect(img.pixels.len == @as(usize, img.width) * img.height * rgb_channels);
            }

            // --- pub fn decodePpm (structure-aware: P6 header + mutated pixels) ---
            {
                var buf: [256]u8 = undefined;
                const w: u32 = @as(u32, smith.valueWithHash(u8, 200) % 4) + 1;
                const h: u32 = @as(u32, smith.valueWithHash(u8, 201) % 4) + 1;
                const hdr = std.mem.print(&buf, "P6\n{d} {d}\n255\n", .{ w, h }) catch unreachable;
                const pixel_bytes = @as(usize, w) * h * rgb_channels;
                if (hdr.len + pixel_bytes <= buf.len) {
                    for (buf[hdr.len .. hdr.len + pixel_bytes], 0..) |*b, i| {
                        b.* = smith.valueWithHash(u8, @intCast(i +| 210));
                    }
                    const ppm = decodePpm(buf[0 .. hdr.len + pixel_bytes]) catch {
                        // Rejection path with truncated / junk bodies
                        var junk: [64]u8 = undefined;
                        for (&junk, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i +| 250));
                        _ = decodePpm(&junk) catch {};
                        return;
                    };
                    try std.testing.expectEqual(w, ppm.width);
                    try std.testing.expectEqual(h, ppm.height);
                    try std.testing.expectEqual(pixel_bytes, ppm.pixels.len);
                } else {
                    var junk: [64]u8 = undefined;
                    for (&junk, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i +| 250));
                    _ = decodePpm(&junk) catch {};
                }
            }

            // --- pub fn resize ---
            {
                const w_raw = smith.valueWithHash(u8, 300);
                const h_raw = smith.valueWithHash(u8, 301);
                const sw: u32 = @as(u32, w_raw % 4) + 1; // 1..4
                const sh: u32 = @as(u32, h_raw % 4) + 1; // 1..4
                const pixel_count = sw * sh * 3;
                const src = allocator.alloc(u8, pixel_count) catch return;
                defer allocator.free(src);
                for (src, 0..) |*b, i| b.* = smith.valueWithHash(u8, @intCast(i +| 400));

                const dw: u32 = @as(u32, smith.valueWithHash(u8, 500) % 4) + 1;
                const dh: u32 = @as(u32, smith.valueWithHash(u8, 501) % 4) + 1;
                const out = resize(allocator, src, sw, sh, dw, dh) catch return;
                defer allocator.free(out);
                try std.testing.expectEqual(dw * dh * 3, out.len);
                for (out) |px| try std.testing.expect(px <= 255);
            }

            // --- pub fn getImageDimensions ---
            // Requires Io and filesystem; verify reference at comptime
            comptime {
                _ = &getImageDimensions;
            }
        }
    }.f, .{});
}

test "resize rejects undersized source" {
    const allocator = std.testing.allocator;
    // 2x2 image needs 12 bytes (2*2*3), but we provide only 3
    try std.testing.expectError(error.InvalidImageSize, resize(allocator, &[_]u8{ 0, 0, 0 }, 2, 2, 1, 1));
}

test "resize rejects zero dimensions" {
    const allocator = std.testing.allocator;
    try std.testing.expectError(error.InvalidImageSize, resize(allocator, &[_]u8{ 0, 0, 0 }, 0, 1, 1, 1));
    try std.testing.expectError(error.InvalidImageSize, resize(allocator, &[_]u8{ 0, 0, 0 }, 1, 0, 1, 1));
    try std.testing.expectError(error.InvalidImageSize, resize(allocator, &[_]u8{ 0, 0, 0 }, 1, 1, 0, 1));
    try std.testing.expectError(error.InvalidImageSize, resize(allocator, &[_]u8{ 0, 0, 0 }, 1, 1, 1, 0));
}

test "decodePpm rejects maxval outside 1..255" {
    // maxval > 255 means two bytes per sample, which this decoder does not read.
    const two_byte = "P6\n1 1\n65535\n\x00\x00\x00\x00\x00\x00";
    try std.testing.expectError(error.InvalidImageFormat, decodePpm(two_byte));
    try std.testing.expectError(error.InvalidImageFormat, decodePpm("P6\n1 1\n0\n\x00\x00\x00"));
    const ok = try decodePpm("P6\n1 1\n255\n\x01\x02\x03");
    try std.testing.expectEqualSlices(u8, &.{ 1, 2, 3 }, ok.pixels);
}

test "decodePpm rejects a pixel run past the end of the buffer" {
    // Header claims 4096x4096 but only three pixel bytes follow: the bounds
    // check must not wrap on the way to the comparison.
    var buf: [64]u8 = undefined;
    const hdr = "P6\n4096 4096\n255\n";
    @memcpy(buf[0..hdr.len], hdr);
    @memset(buf[hdr.len..], 0);
    try std.testing.expectError(error.InvalidImageSize, decodePpm(buf[0 .. hdr.len + 3]));
}

test "getImageDimensions rejects IHDR dimensions over the decoder cap" {
    const io = std.testing.io;
    var path_buf: [64]u8 = undefined;
    const path = try std.mem.print(&path_buf, "test_image_dims_{d}.png", .{std.c.getpid()});
    const file = try std.Io.Dir.cwd().createFile(io, path, .{});
    defer std.Io.Dir.cwd().deleteFile(io, path) catch {};
    // Header only: signature + IHDR length/type + 10000x10000 (over the 4096
    // cap both decoders enforce), padded to the 24 bytes the probe reads.
    var buf: [32]u8 = @splat(0);
    @memcpy(buf[0..png_signature.len], &png_signature);
    buf[11] = 13;
    @memcpy(buf[12..16], &chunk_ihdr);
    std.mem.writeInt(u32, buf[16..20], 10000, .big);
    std.mem.writeInt(u32, buf[20..24], 10000, .big);
    buf[24] = 8;
    buf[25] = 2;
    try file.writePositionalAll(io, &buf, 0);
    file.close(io);
    try std.testing.expectError(error.InvalidImageSize, getImageDimensions(io, path));
}
