#include "inference.h"
#include "program.h"

#include <stdio.h>
#include <string.h>

static uint8_t *dump;

static void trace_layer(unsigned op, const uint8_t *data, unsigned n) {
    (void)op;
    memcpy(dump,data,n);
    dump+=n;
}

#ifdef _WIN32
__declspec(dllexport)
#endif
int reference(const uint8_t *rgb, const uint8_t *weights, uint8_t *logits, uint8_t *mask,
              uint8_t *trace) {
    dump=trace;
    int error=inference(rgb,weights,cpu_conv,trace ? trace_layer : NULL,logits,NULL);
    if (error) return error;
    labels_from_logits(logits,mask);
    return 0;
}
