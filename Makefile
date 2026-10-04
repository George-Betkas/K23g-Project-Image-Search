#Compiler and Comp Flags
CXX = g++
CXXFLAGS = -std=c++17 -Wall -g

#Source Files
SRCS = main.cpp ReadSplitData.cpp StoreSplitData.cpp

#Object Files
OBJS = $(SRCS:.cpp=.o)

#Executable
EXEC = search

#Default Target
all: $(EXEC)

#Rules for building the execs
$(EXEC): $(OBJS)
	$(CXX) $(CXXFLAGS) -o $@ $^

#Rules for building the objs
%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c -o $@ $<

#Clean target 
clean: 
	rm -f $(OBJS) $(EXEC) 

.PHONY: all clean
