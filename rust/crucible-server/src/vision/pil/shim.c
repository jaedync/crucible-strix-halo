/* The C side of the Rust port of Pillow's image decoders (rust/crucible-server/src/vision/pil).
 *
 * It holds what cannot be safe Rust: the libjpeg decoder (its error handler must longjmp), zlib inflate and the
 * libwebp animation decoder. The JPEG part follows Pillow 12.3.0 src/libImaging/JpegDecode.c line by line, so
 * the same libjpeg-turbo calls run with the same settings and the same suspending source. */
#include <setjmp.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <jpeglib.h>
#include <webp/decode.h>
#include <webp/demux.h>
#include <zlib.h>

/* ---------------------------------------------------------------- JPEG (JpegDecode.c) */

#define PIL_JPEG_MAX_SCANS 128
#define PIL_JPEG_MAX_MEMORY (128L * 1024L * 1024L)

typedef struct {
    struct jpeg_source_mgr pub;
    long skip;
} pil_source;

typedef struct {
    struct jpeg_error_mgr pub;
    jmp_buf setjmp_buffer;
} pil_error;

typedef struct {
    struct jpeg_decompress_struct cinfo;
    pil_error error;
    pil_source source;
    struct jpeg_progress_mgr progress;
    int out_kind; /* 0: L (JCS_GRAYSCALE), 1: RGBX (JCS_EXT_RGBX), 2: CMYK (JCS_CMYK) */
    int state;
    int xsize, ysize, y;
    int created;
    size_t row_bytes;   /* state->bytes: bits of the rawmode times xsize, in bytes */
    unsigned char *line; /* state->buffer */
    unsigned char *rows; /* ysize * row_bytes: the scanlines, unpacked by the Rust side */
} pil_jpeg;

static void pil_stub(j_decompress_ptr cinfo) { (void)cinfo; }

static boolean pil_fill_input_buffer(j_decompress_ptr cinfo) {
    (void)cinfo;
    return FALSE; /* Suspension */
}

static void pil_skip_input_data(j_decompress_ptr cinfo, long num_bytes) {
    pil_source *source = (pil_source *)cinfo->src;
    if (num_bytes <= 0) {
        return;
    }
    if ((size_t)num_bytes > source->pub.bytes_in_buffer) {
        source->skip = num_bytes - (long)source->pub.bytes_in_buffer;
        source->pub.next_input_byte += source->pub.bytes_in_buffer;
        source->pub.bytes_in_buffer = 0;
    } else {
        source->pub.bytes_in_buffer -= (size_t)num_bytes;
        source->pub.next_input_byte += num_bytes;
        source->skip = 0;
    }
}

static void pil_error_exit(j_common_ptr cinfo) {
    pil_error *error = (pil_error *)cinfo->err;
    longjmp(error->setjmp_buffer, 1);
}

static void pil_progress_monitor(j_common_ptr cinfo) {
    if (cinfo->is_decompressor) {
        j_decompress_ptr dinfo = (j_decompress_ptr)cinfo;
        if (dinfo->input_scan_number > PIL_JPEG_MAX_SCANS) {
            pil_error *error = (pil_error *)cinfo->err;
            longjmp(error->setjmp_buffer, 1);
        }
    }
}

static int pil_jpeg_dims_ok(const pil_jpeg *context) {
    JDIMENSION width = context->cinfo.output_width;
    JDIMENSION height = context->cinfo.output_height;
    int components = context->cinfo.output_components;
    if (width == 0 || height == 0 || components <= 0 || context->xsize <= 0 || context->ysize <= 0) {
        return 0;
    }
    if (width != (JDIMENSION)context->xsize || height != (JDIMENSION)context->ysize) {
        return 0;
    }
    if ((size_t)width > context->row_bytes / (size_t)components) {
        return 0;
    }
    return 1;
}

static void pil_output(j_common_ptr cinfo) { (void)cinfo; }

pil_jpeg *pil_jpeg_new(int out_kind, int xsize, int ysize, unsigned char *rows, size_t row_bytes) {
    pil_jpeg *context;
    if (xsize <= 0 || ysize <= 0) {
        return NULL;
    }
    context = calloc(1, sizeof(pil_jpeg));
    if (!context) {
        return NULL;
    }
    context->line = calloc(1, row_bytes ? row_bytes : 1);
    if (!context->line) {
        free(context);
        return NULL;
    }
    context->out_kind = out_kind;
    context->xsize = xsize;
    context->ysize = ysize;
    context->rows = rows;
    context->row_bytes = row_bytes;
    return context;
}

/* ImagingJpegDecode: the bytes consumed, or -1 at the end. *errcode is 0, or -2 (IMAGING_CODEC_BROKEN). */
long pil_jpeg_decode(pil_jpeg *context, const unsigned char *buf, size_t bytes, int *errcode) {
    int ok;
    *errcode = 0;
    if (setjmp(context->error.setjmp_buffer)) {
        jpeg_destroy_decompress(&context->cinfo);
        context->created = 0;
        *errcode = -2;
        return -1;
    }
    if (!context->state) {
        context->cinfo.err = jpeg_std_error(&context->error.pub);
        context->error.pub.error_exit = pil_error_exit;
        context->error.pub.output_message = pil_output;
        jpeg_create_decompress(&context->cinfo);
        context->created = 1;
        if (context->cinfo.mem) {
            context->cinfo.mem->max_memory_to_use = PIL_JPEG_MAX_MEMORY;
        }
        context->progress.progress_monitor = pil_progress_monitor;
        context->cinfo.progress = &context->progress;
        context->cinfo.src = (void *)&context->source;
        context->source.pub.init_source = pil_stub;
        context->source.pub.fill_input_buffer = pil_fill_input_buffer;
        context->source.pub.skip_input_data = pil_skip_input_data;
        context->source.pub.resync_to_restart = jpeg_resync_to_restart;
        context->source.pub.term_source = pil_stub;
        context->source.pub.bytes_in_buffer = 0;
        context->source.skip = 0;
        context->state = 1;
    }
    context->source.pub.next_input_byte = buf;
    context->source.pub.bytes_in_buffer = bytes;
    if (context->source.skip > 0) {
        pil_skip_input_data(&context->cinfo, context->source.skip);
        if (context->source.skip > 0) {
            return (long)(context->source.pub.next_input_byte - buf);
        }
    }
    switch (context->state) {
        case 1:
            do {
                ok = jpeg_read_header(&context->cinfo, FALSE);
            } while (ok == JPEG_HEADER_TABLES_ONLY);
            if (ok == JPEG_SUSPENDED) {
                break;
            }
            /* jpegmode is "" in Pillow's JPEG tile: the decoder guesses the file colour space. */
            if (context->out_kind == 0) {
                context->cinfo.out_color_space = JCS_GRAYSCALE;
            } else if (context->out_kind == 1) {
                context->cinfo.out_color_space = JCS_EXT_RGBX;
            } else {
                context->cinfo.out_color_space = JCS_CMYK;
            }
            /* Verify output dimensions before jpeg_start_decompress allocates DCT virtual arrays. */
            jpeg_calc_output_dimensions(&context->cinfo);
            if (!pil_jpeg_dims_ok(context)) {
                jpeg_destroy_decompress(&context->cinfo);
                context->created = 0;
                *errcode = -2;
                return -1;
            }
            context->state++;
            /* fall through */
        case 2:
            if (!jpeg_start_decompress(&context->cinfo)) {
                break;
            }
            /* Re-verify output dimensions after start_decompress before reading scanlines into context->line. */
            if (!pil_jpeg_dims_ok(context)) {
                jpeg_destroy_decompress(&context->cinfo);
                context->created = 0;
                *errcode = -2;
                return -1;
            }
            context->state++;
            /* fall through */
        case 3:
            ok = 1;
            while (context->y < context->ysize) {
                JSAMPROW row = context->line;
                ok = jpeg_read_scanlines(&context->cinfo, &row, 1);
                if (ok != 1) {
                    break;
                }
                memcpy(context->rows + (size_t)context->y * context->row_bytes, context->line, context->row_bytes);
                context->y++;
            }
            if (ok != 1) {
                break;
            }
            context->state++;
            /* fall through */
        case 4:
            if (!jpeg_finish_decompress(&context->cinfo)) {
                if (context->y < context->ysize) {
                    break;
                }
            }
            jpeg_destroy_decompress(&context->cinfo);
            context->created = 0;
            return -1;
    }
    return (long)(context->source.pub.next_input_byte - buf);
}

void pil_jpeg_free(pil_jpeg *context) {
    if (!context) {
        return;
    }
    if (context->created) {
        jpeg_destroy_decompress(&context->cinfo);
    }
    free(context->line);
    free(context);
}

/* ---------------------------------------------------------------- zlib */

void *pil_inflate_new(void) {
    z_stream *stream = calloc(1, sizeof(z_stream));
    if (!stream) {
        return NULL;
    }
    if (inflateInit(stream) != Z_OK) {
        free(stream);
        return NULL;
    }
    return stream;
}

/* One inflate(Z_NO_FLUSH or Z_SYNC_FLUSH) call. Returns the zlib code; *in_used and *out_made count the bytes. */
int pil_inflate(void *handle, const unsigned char *in, size_t in_len, unsigned char *out, size_t out_len, int flush,
                size_t *in_used, size_t *out_made) {
    z_stream *stream = handle;
    int err;
    if (in_len > 0xffffffffu || out_len > 0xffffffffu) {
        return Z_BUF_ERROR - 100;
    }
    stream->next_in = (Bytef *)in;
    stream->avail_in = (uInt)in_len;
    stream->next_out = out;
    stream->avail_out = (uInt)out_len;
    err = inflate(stream, flush ? Z_SYNC_FLUSH : Z_NO_FLUSH);
    *in_used = in_len - stream->avail_in;
    *out_made = out_len - stream->avail_out;
    return err;
}

void pil_inflate_free(void *handle) {
    if (!handle) {
        return;
    }
    inflateEnd((z_stream *)handle);
    free(handle);
}

unsigned long pil_crc32(unsigned long crc, const unsigned char *data, size_t len) {
    while (len > 0) {
        uInt part = len > 0x40000000u ? 0x40000000u : (uInt)len;
        crc = crc32(crc, data, part);
        data += part;
        len -= part;
    }
    return crc;
}

/* ---------------------------------------------------------------- WebP (_webp.c _anim_decoder_new) */

typedef struct {
    WebPData data;
    WebPAnimDecoder *dec;
    WebPAnimInfo info;
    int rgba; /* 1: rawmode RGBA, 0: RGBX */
} pil_webp;

/* Parse WebP canvas dimensions and alpha via WebPDemux without allocating animation canvas buffers. */
static int pil_webp_probe_dims(const unsigned char *bytes, size_t size,
                               uint32_t *width, uint32_t *height, int *rgba) {
    WebPDecoderConfig config;
    WebPData source;
    WebPDemuxer *dmux;
    uint32_t w;
    uint32_t h;

    if (!bytes || size == 0 || !width || !height || !rgba) {
        return 0;
    }
    *rgba = 1;
    if (WebPGetFeatures(bytes, size, &config.input) == VP8_STATUS_OK) {
        if (!config.input.has_alpha) {
            *rgba = 0;
        }
    }
    source.bytes = bytes;
    source.size = size;
    dmux = WebPDemux(&source);
    if (!dmux) {
        return 0;
    }
    w = WebPDemuxGetI(dmux, WEBP_FF_CANVAS_WIDTH);
    h = WebPDemuxGetI(dmux, WEBP_FF_CANVAS_HEIGHT);
    WebPDemuxDelete(dmux);
    if (w == 0 || h == 0) {
        return 0;
    }
    *width = w;
    *height = h;
    return 1;
}

int pil_webp_probe(const unsigned char *bytes, size_t size, unsigned *width, unsigned *height, int *rgba) {
    uint32_t w = 0;
    uint32_t h = 0;
    if (!width || !height || !pil_webp_probe_dims(bytes, size, &w, &h, rgba)) {
        return 0;
    }
    *width = (unsigned)w;
    *height = (unsigned)h;
    return 1;
}

/* Returns NULL where Pillow raises "could not create decoder object" or when canvas pixels exceed max_pixels. */
pil_webp *pil_webp_new(const unsigned char *bytes, size_t size, uint64_t max_pixels) {
    WebPData source;
    uint32_t w = 0;
    uint32_t h = 0;
    int rgba = 1;
    uint64_t pixels;
    pil_webp *webp;

    if (!pil_webp_probe_dims(bytes, size, &w, &h, &rgba)) {
        return NULL;
    }
    pixels = (uint64_t)w * (uint64_t)h;
    if (pixels > max_pixels || pixels > (uint64_t)(SIZE_MAX / 4)) {
        return NULL;
    }
    webp = calloc(1, sizeof(pil_webp));
    if (!webp) {
        return NULL;
    }
    webp->rgba = rgba;
    source.bytes = bytes;
    source.size = size;
    if (WebPDataCopy(&source, &webp->data)) {
        webp->dec = WebPAnimDecoderNew(&webp->data, NULL);
        if (webp->dec) {
            if (WebPAnimDecoderGetInfo(webp->dec, &webp->info) &&
                webp->info.canvas_width == w && webp->info.canvas_height == h) {
                return webp;
            }
            WebPAnimDecoderDelete(webp->dec);
        }
        WebPDataClear(&webp->data);
    }
    free(webp);
    return NULL;
}

/* The first frame: the canvas (width * 4 * height bytes, RGBA), or NULL where Pillow raises. */
const unsigned char *pil_webp_next(pil_webp *webp) {
    uint8_t *buf;
    int timestamp;
    if (!WebPAnimDecoderGetNext(webp->dec, &buf, &timestamp)) {
        return NULL;
    }
    return buf;
}

void pil_webp_free(pil_webp *webp) {
    if (!webp) {
        return;
    }
    WebPAnimDecoderDelete(webp->dec);
    WebPDataClear(&webp->data);
    free(webp);
}
