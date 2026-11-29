# Builds the C and C++ examples against a prebuilt Quintrit C library with GNU make (Linux).
#
#   make test                       inside examples/ of an extracted quintrit-c-<platform> archive: builds everything
#                                   and runs the two kernel examples, which need no model
#   make QUINTRIT=<directory>       the same with these sources and the library of an archive extracted elsewhere
#   make STATIC=1                   links the static library, so that the programs need no .so file (in build-static/)
#   build/c_generate model.gguf     the generate examples need a ternary GGUF model
#
# To build the library from its Rust sources instead, use the CMakeLists.txt next to this file.

QUINTRIT ?= ..
CFLAGS   ?= -O2 -Wall -Wextra
CXXFLAGS ?= -O2 -Wall -Wextra

ifeq ($(STATIC),1)
  BUILD := build-static
  QUINTRIT_LIBS := $(QUINTRIT)/lib/libquintrit_c.a -lpthread -ldl -lm
else
  BUILD := build
  QUINTRIT_LIBS := -L$(QUINTRIT)/lib -lquintrit_c -Wl,-rpath,$(abspath $(QUINTRIT)/lib)
endif

NAMES    := gemv generate generate_gpu
PROGRAMS := $(NAMES:%=$(BUILD)/c_%) $(NAMES:%=$(BUILD)/cpp_%)

.PHONY: all test clean
all: $(PROGRAMS)

$(BUILD)/c_%: c/%.c $(QUINTRIT)/include/quintrit.h | $(BUILD)
	$(CC) -std=c99 $(CPPFLAGS) $(CFLAGS) -I$(QUINTRIT)/include $< -o $@ $(LDFLAGS) $(QUINTRIT_LIBS) $(LDLIBS)

$(BUILD)/cpp_%: cpp/%.cpp $(QUINTRIT)/include/quintrit.h $(QUINTRIT)/include/quintrit.hpp | $(BUILD)
	$(CXX) -std=c++11 $(CPPFLAGS) $(CXXFLAGS) -I$(QUINTRIT)/include $< -o $@ $(LDFLAGS) $(QUINTRIT_LIBS) $(LDLIBS)

$(BUILD):
	mkdir -p $@

# Only reached when the header does not exist.
$(QUINTRIT)/include/quintrit.h:
	$(error No Quintrit library in "$(QUINTRIT)": extract a quintrit-c-<platform> release archive and run make QUINTRIT=<its directory>)

test: all
	$(BUILD)/c_gemv
	$(BUILD)/cpp_gemv

clean:
	rm -rf build build-static
