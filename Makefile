# CoSPAR build. The MOSFHET backend is vendored in-tree under ./mosfhet
# (Apache-2.0, unmodified; see mosfhet/LICENSE and NOTICE), so no external
# checkout is required. Override MOSFHET_DIR=/path/to/MOSFHET to build against
# a different copy of the backend.

MOSFHET_DIR ?= ./mosfhet
UNAME_M     := $(shell uname -m)

ifneq ($(UNAME_M),x86_64)
  PORTABLE_BUILD := 1
endif

ifneq ($(MAKECMDGOALS),clean)
  ifeq ($(wildcard $(MOSFHET_DIR)/include/mosfhet.h),)
    $(error MOSFHET_DIR=$(MOSFHET_DIR) not found (missing include/mosfhet.h); set MOSFHET_DIR=/path/to/MOSFHET)
  endif
endif

ifdef PORTABLE_BUILD
  CC          ?= cc
  CXX         ?= c++
  AR          ?= ar
  COMMON_WARN := -DNDEBUG -Wall -Wno-unused-function -Wno-unused-result
  PORT_DEFS   := -DPORTABLE_BUILD -DUSE_SHAKE -DUSE_COMPRESSED_TRLWE -I$(MOSFHET_DIR)/include
  CFLAGS      := -O3 $(COMMON_WARN) $(PORT_DEFS)
  CXXFLAGS    := -O3 -std=c++17 $(COMMON_WARN) $(PORT_DEFS) -Iinclude
  PORT_SRCS   := keyswitch.c bootstrap.c bootstrap_ga.c tlwe.c trlwe.c trgsw.c \
                 misc.c polynomial.c register.c sha3/fips202.c fft/karatsuba.c \
                 trlwe_compressed.c fft/ffnt/ffnt.c
  BACKEND_C   := $(addprefix $(MOSFHET_DIR)/src/, $(PORT_SRCS))
else
  ifneq ($(MAKECMDGOALS),clean)
    include $(MOSFHET_DIR)/Makefile.def
  endif
  CXX         ?= g++
  AR          ?= ar
  FilterLm    := $(filter-out -lm,$(FLAGS))
  FilterCxx   := $(filter-out -lm -funroll-all-loops,$(FLAGS))
  CFLAGS      := -O3 $(FilterLm)
  CXXFLAGS    := -O3 -std=c++17 $(FilterCxx) -Iinclude
  BACKEND_C   := $(SRC_MOSFHET)
endif

BACKEND_OBJ := $(patsubst $(MOSFHET_DIR)/%,build/mosfhet/%.o,$(BACKEND_C))
HEADERS     := $(wildcard include/*.hpp)
TARGETS     := build/bench_cospar_s build/bench_cospar_b build/test_cospar

.PHONY: all test clean

all: $(TARGETS)

build/libmosfhet.a: $(BACKEND_OBJ)
	@mkdir -p $(dir $@)
	$(AR) rcs $@ $^

build/mosfhet/%.c.o: $(MOSFHET_DIR)/%.c
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

build/mosfhet/%.s.o: $(MOSFHET_DIR)/%.s
	@mkdir -p $(dir $@)
	$(CC) $(CFLAGS) -c $< -o $@

build/bench_cospar_s: src/bench_cospar_s.cpp $(HEADERS) build/libmosfhet.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< build/libmosfhet.a -lm -o $@

build/bench_cospar_b: src/bench_cospar_b.cpp $(HEADERS) build/libmosfhet.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< build/libmosfhet.a -lm -o $@

build/test_cospar: tests/test_cospar.cpp $(HEADERS) build/libmosfhet.a
	@mkdir -p $(dir $@)
	$(CXX) $(CXXFLAGS) $< build/libmosfhet.a -lm -o $@

test: build/test_cospar
	./build/test_cospar

clean:
	rm -rf build
