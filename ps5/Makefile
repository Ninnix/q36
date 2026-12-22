# Reuse the engine's shader recipes without touching its host build outputs.
include $(ROOT)/Makefile
VULKAN_SHADERS += vulkan/delta_net_cols4_f16.spv
VPATH := $(ROOT)
.DEFAULT_GOAL := objects
PS5_FLAGS := -O2 -march=znver2 -std=c11 -D_GNU_SOURCE -fno-finite-math-only \
    -ffunction-sections -fdata-sections -Wall -Wextra -Wno-unreachable-code-generic-assoc \
    -I$(ROOT) -I. -I$(HEADERS)
PS5_SOURCES := q36 q36_vulkan q36_image q36_ssd q36_distributed
PS5_OBJECTS := $(addprefix engine-,$(addsuffix .o,$(PS5_SOURCES)))

.PHONY: objects
objects: $(PS5_OBJECTS) engine-shaders.o main.o inference.o http.o dispatch.o ui.o video.o agent.o

vulkan/delta_net_cols4_f16.spv: $(ROOT)/vulkan/delta_net_cols4_f16.comp
	$(GLSLC) -O --target-env=vulkan1.1 -o $@ $<

engine-%.o: $(ROOT)/%.c
	$(CC) $(PS5_FLAGS) -c $< -o $@

engine-q36.o engine-q36_vulkan.o: PS5_FLAGS += -DQ36_PS5_DIRECT
engine-q36.o engine-q36_vulkan.o main.o: $(ROOT)/ps5/loader.h
engine-q36_vulkan.o main.o: $(ROOT)/ps5/service.h
inference.o: $(ROOT)/q36.h
agent.o: $(ROOT)/q36_tool_text.h

main.o inference.o http.o ui.o video.o agent.o engine-q36_vulkan.o: PS5_FLAGS += -DQ36_PS5_UI
main.o inference.o http.o ui.o video.o agent.o engine-q36_vulkan.o: $(ROOT)/ps5/ui.h
inference.o http.o ui.o video.o agent.o: %.o: $(ROOT)/ps5/%.c $(ROOT)/ps5/service.h $(ROOT)/ps5/loader.h
	$(CC) $(PS5_FLAGS) -c $< -o $@

shaders.inc: $(VULKAN_SHADERS) $(ROOT)/ps5/gen_shaders.py
	python3 $(ROOT)/ps5/gen_shaders.py $@ $(VULKAN_SHADERS)

engine-shaders.o: $(ROOT)/ps5/shaders.c $(ROOT)/ps5/shaders.h shaders.inc
	$(CC) $(PS5_FLAGS) -c $< -o $@

engine-q36_vulkan.o: $(ROOT)/q36_vulkan.c dispatch.h $(ROOT)/ps5/shaders.h
	$(CC) $(PS5_FLAGS) -DQ36_EMBED_SHADERS -include dispatch.h -c $< -o $@

main.o: $(ROOT)/ps5/main.c $(ROOT)/ps5/shaders.h
	$(CC) $(PS5_FLAGS) -DQ36_REVISION='"$(REVISION)"' -c $< -o $@

dispatch.o: $(ROOT)/ps5/dispatch.c dispatch.h vk_functions.inc
	$(CC) $(PS5_FLAGS) -c $< -o $@
