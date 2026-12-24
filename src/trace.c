// Optional build-time check of the fixed partition/mode symbols in av1_tile.py.
// Link with the pinned, static libaom encoder. Record only our own synthetic
// inter picture, never user videos or model inputs. No driver hooks.
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

extern void __real_od_ec_encode_bool_q15(void *, int, unsigned);
extern void __real_od_ec_encode_cdf_q15(void *, int, const uint16_t *, int);
extern void __real_od_ec_enc_init(void *, uint32_t);
extern unsigned char *__real_od_ec_enc_done(void *, uint32_t *);

static FILE *sink;
static void *current;
void __wrap_od_ec_enc_init(void *ec, uint32_t size) {
    __real_od_ec_enc_init(ec, size);
    const char *out = getenv("CODEC_LAB_TRACE");
    if (out) {
        if (sink) fclose(sink);
        sink = fopen(out, "w");
        if (!sink) abort();
        current = ec;
    }
}
void __wrap_od_ec_encode_bool_q15(void *ec, int bit, unsigned p) {
    if (sink && ec == current) fprintf(sink, "B %d %u\n", bit, p);
    __real_od_ec_encode_bool_q15(ec, bit, p);
}
void __wrap_od_ec_encode_cdf_q15(void *ec, int sym, const uint16_t *cdf, int n) {
    if (sink && ec == current) {
        fprintf(sink, "S %d %d %u %u\n", sym, n, sym ? cdf[sym-1] : 32768, cdf[sym]);
    }
    __real_od_ec_encode_cdf_q15(ec, sym, cdf, n);
}
unsigned char *__wrap_od_ec_enc_done(void *ec, uint32_t *nbytes) {
    unsigned char *data = __real_od_ec_enc_done(ec, nbytes);
    if (sink && ec == current) {
        fprintf(sink, "T ");
        for (uint32_t i=0; i<*nbytes; ++i) fprintf(sink, "%02x", data[i]);
        fputc('\n', sink);
        fclose(sink);
        sink = NULL;
        current = NULL;
    }
    return data;
}
