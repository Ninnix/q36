CC ?= cc
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -Wshadow -Wno-unused-function
LDFLAGS ?=
LDLIBS ?= -lm -pthread

all: qwen36-quantize

test: qwen36-quantize
	python3 tests/test_strip_nextn.py ./qwen36-quantize
	python3 tests/test_mtp_tools.py ./qwen36-quantize

test-dflash:
	python3 tests/test_muse_dflash.py

test-nemochonk-mtp:
	python3 tests/test_nemochonk_mtp.py

qwen36-quantize: qwen36-quantize.c quants.c quants.h ../q36_iq_tables.h ../q36_iq3s_grid_values.inc
	$(CC) $(CFLAGS) -o $@ qwen36-quantize.c quants.c $(LDFLAGS) $(LDLIBS)

clean:
	rm -f qwen36-quantize

.PHONY: all clean test test-dflash test-nemochonk-mtp
