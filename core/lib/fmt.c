#include "fmt.h"
#include <stdint.h>

typedef struct { char *b; size_t n, len; } out_t;

static void put(out_t *o, char c) {
    if (o->len + 1 < o->n) o->b[o->len] = c;
    o->len++;
}

static void put_num(out_t *o, uint64_t v, int base, int upper, int neg, int width, int zero) {
    char tmp[24];
    int i = 0;
    const char *dg = upper ? "0123456789ABCDEF" : "0123456789abcdef";
    if (v == 0) tmp[i++] = '0';
    while (v) { tmp[i++] = dg[v % (uint64_t)base]; v /= (uint64_t)base; }
    int total = i + (neg ? 1 : 0);
    if (neg && zero) put(o, '-');
    for (; total < width; total++) put(o, zero ? '0' : ' ');
    if (neg && !zero) put(o, '-');
    while (i) put(o, tmp[--i]);
}

int pk_vsnprintf(char *buf, size_t n, const char *fmt, va_list ap) {
    out_t o = { buf, n, 0 };
    for (; *fmt; fmt++) {
        if (*fmt != '%') { put(&o, *fmt); continue; }
        fmt++;
        int zero = 0, width = 0, lng = 0, left = 0;
        if (*fmt == '-') { left = 1; fmt++; }
        if (*fmt == '0') { zero = 1; fmt++; }
        while (*fmt >= '0' && *fmt <= '9') width = width * 10 + (*fmt++ - '0');
        while (*fmt == 'l') { lng++; fmt++; }
        switch (*fmt) {
        case 's': { const char *s = va_arg(ap, const char *); if (!s) s = "(null)";
                    int l = 0; while (s[l]) l++;
                    if (!left) for (int k = l; k < width; k++) put(&o, ' ');
                    while (*s) put(&o, *s++);
                    if (left) for (; l < width; l++) put(&o, ' ');
                    break; }
        case 'c': put(&o, (char)va_arg(ap, int)); break;
        case 'd': { int64_t v = lng ? va_arg(ap, long long) : (int64_t)va_arg(ap, int);
                    int neg = v < 0; put_num(&o, neg ? (uint64_t)(-v) : (uint64_t)v, 10, 0, neg, width, zero); break; }
        case 'u': { uint64_t v = lng ? va_arg(ap, unsigned long long) : (uint64_t)va_arg(ap, unsigned);
                    put_num(&o, v, 10, 0, 0, width, zero); break; }
        case 'x': case 'X': { uint64_t v = lng ? va_arg(ap, unsigned long long) : (uint64_t)va_arg(ap, unsigned);
                    put_num(&o, v, 16, *fmt == 'X', 0, width, zero); break; }
        case 'p': { put(&o, '0'); put(&o, 'x'); put_num(&o, (uint64_t)(uintptr_t)va_arg(ap, void *), 16, 0, 0, 16, 1); break; }
        case '%': put(&o, '%'); break;
        case 0: fmt--; break;
        default: put(&o, '%'); put(&o, *fmt); break;
        }
    }
    if (n > 0) buf[o.len < n ? o.len : n - 1] = 0;
    return (int)(o.len < n ? o.len : (n ? n - 1 : 0));
}

int pk_snprintf(char *buf, size_t n, const char *fmt, ...) {
    va_list ap; va_start(ap, fmt);
    int r = pk_vsnprintf(buf, n, fmt, ap);
    va_end(ap);
    return r;
}
