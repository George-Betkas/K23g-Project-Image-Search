# Compiler and Flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -g -O2 -Iinclude -isystem /usr/include/opencv4 -isystem /usr/include/eigen3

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
	SVD.cpp \
	DLT.cpp \
    RANSAC.cpp \
)

# Object Files (mapped to the build directory)
OBJS = $(patsubst $(SRC_DIR)/%.cpp, $(BUILD_DIR)/%.o, $(SRCS))

# Executables
EXEC = verify


# Default Target
all: $(EXEC) 

# Rules for building the main search executable
$(EXEC): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LIBS)


# Rules for building object files in build/
$(BUILD_DIR)/%.o: $(SRC_DIR)/%.cpp | $(BUILD_DIR)
	$(CXX) $(CXXFLAGS) -c -o $@ $<

# Create build directory automatically if it doesn't exist
$(BUILD_DIR):
	mkdir -p $(BUILD_DIR)

# Clean target
clean: 
	rm -f $(BUILD_DIR)/* $(EXEC) 

.PHONY: all clean