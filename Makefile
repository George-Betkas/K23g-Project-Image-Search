#Compiler and Comp Flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -g -isystem /usr/include/opencv4

#Libraries
LIBS = $(shell pkg-config --libs opencv4)

#Source Files
SRCS = main.cpp ReadSplitData.cpp StoreSplitData.cpp ReadHPatchesData.cpp ImageVector.cpp kmeans.cpp ExactSearcher.cpp LSHSearcher.cpp HypercubeSearcher.cpp IVFFlat.cpp IVFPQ.cpp Recall.cpp

#Object Files
OBJS = $(SRCS:.cpp=.o)

#Executable
EXEC = search

#Default Target
all: $(EXEC)

#Rules for building the execs
$(EXEC): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^ $(LIBS)

#Rules for building the objs
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

#Clean target 
clean: 
	rm -f $(OBJS) $(EXEC) 

.PHONY: all clean
