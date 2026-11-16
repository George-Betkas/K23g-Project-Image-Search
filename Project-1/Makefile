# Compiler and Flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -g -Iinclude -isystem /usr/include/opencv4

# Directories
SRC_DIR = src
INC_DIR = include
BUILD_DIR = build

# Libraries
LIBS = $(shell pkg-config --libs opencv4)

# Source Files
SRCS = $(addprefix $(SRC_DIR)/, \
    main.cpp \
    ReadSplitData.cpp \
    StoreSplitData.cpp \
    ReadHPatchesData.cpp \
    ImageVector.cpp \
    kmeans.cpp \
    ExactSearcher.cpp \
    LSHSearcher.cpp \
    HypercubeSearcher.cpp \
    IVFFlat.cpp \
    IVFPQ.cpp \
    Recall.cpp \
)

# Object Files (mapped to the build directory)
OBJS = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))

# Executables
EXEC = search
RUN_EXPS = run_experiments

# Default Target
all: $(EXEC) $(RUN_EXPS)

# Rules for building the main search executable
$(EXEC): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LIBS)

# Rules for building run_experiments executable
$(RUN_EXPS): $(SRC_DIR)/run_experiments.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

# Rules for building object files in build/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# Create build directory automatically if it doesn't exist
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Clean target
clean: 
	rm -f $(BUILD_DIR)/* $(EXEC) $(RUN_EXPS)

.PHONY: all clean