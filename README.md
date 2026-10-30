### Read Split Data

- `ReadSplitData()`: We read the sequence names and their subsets from inside the split file
- `GetSplitSize()`: Gets the number of loaded seqs
- `GetSplitSequence()`: Returns a sequence at a given position
- `PrintSequences()`: prints the number of sequences in a subset

### Store Split Data

- `Sequence()`: Stores the sequence name and subset
- `GetName() && GetSubset()`: Gets the sequence name and subset
- `SplitStore::Insert()`: Adds a sequence
- `SplitStore::GetSize()`: Returns the number of saved sequences
- `SplitStore::GetSequence()`: Gets a sequence by position

### Read HPatches Data

- `GetImageDescriptors()`: Loads an image in grayscale and extracts the SIFT descriptors 
- `GetHPatchesTrainingDescriptors()`: Processes all training sequences and selects a random "S" amount of descriptors per image. 

### Image Vector

- `Image()`: Constructs an image with it's ID, dataset and kind
- `CreateImageVector()`: Assigns every SIFT descriptor to it's nearest center and builds a histogram. Then applies the formula to normalize it and get the image vector
- `getter functions`: Return the saved images information

### K-Means Implementation

- `distance()`: Calculates the squared Euclidean distance between descriptors and accesses their values through `.data()` pointers
- `initializeKMeans()`: selects the initial centers and stores the nearest center distance to update it later on only over new added centers
- `runKMeans()`: Assigns descriptors to their nearest centers and then updates them.
- `SaveCentroids()`: Saves the centers dimensions and values to a text file
- `LoadCentroids()`: Reads saved centers from a file 

#### K-Means Implementation
For the kmeans implementation we use a k-means++ initialization, followed by repeated assignments and center update steps.

Then, in every iteration of runKMeans(), descriptors are assigned to their nearest center and the latter get updated using the mean of the descriptors inside them. The training stops when there are no changed in the assignments or after 30 iterations.

###### Optimizations

There were a few tries at optimizing the runtime of our k-means implementation.

We use a 30 interration stoppage, because during our experimentations, we observed that when we provide higher amounts of -vocab, the assignments stopped decreasing after the first ~25 iterations, and points where being reassigned back and forth. We will go through a better method later in the semester. 

Centroid updates use a <vector<vector<double>>> sum and a vector counter. Then, all cluster sums are calculated in one pass, insted of scanning all the descriptors separately.

However, the most effective optimization step came after we started accessing vector elements during distance calculations usng ".data()" pointers. This reduced the speed of each iteration significantly.

We also save vocabulary centers to a text file to be used in later executions without repeating the training step.


### Εxact Searcher

### LSH Searcher

### HypercubeSearcher

### IVFFlat

- `IVFFlatSearch()`: Stores the cluster, probe and seedcount
- `buildIndex()`: trains the centers on a random sample of ~sqrt(n) database vectors. Then assigns every vector to the nearest center and saves it's index in an inverted list
- `vectorDistance()`: gets the EUclidean distance of the image vectors
- `search()`: selects the nearest nprobe lists and calculates the vector distances to their images. Then it returns up to 10 results

### IVFPQ

- `IVFPQSearch()`: Stores the cluster, probe and seedcount along with the PQ parameters
- `buildIndex()`: it creates the inverted lists and then gets each images residual from it's assigned center. They are then split into `M` subvectors and used to train a codebook for every subvector posiion, with up to `2^nbits` centers. It saves the resulting codeword indexes for each image
- `vectorDistance()`: gets the EUclidean distance of the image vectors
- `search()`: Selects the nearest inverted lists and calculates the residual of a query for each list. Then we build a lookup table containing the distances of the images to the codebook centers. We then return the results.


### Recall
- `getHPatchesImageIds()`: Gets the 5 relevant image ids from the query's path in hpatches folder
- `RecallK()`: Calculates the fraction of relevant images found withing `k` results. We use an unordered_set to avoid counting the same image twice
- `MeanRecallK()`: Gets the average Recall@K of all queries
- `APK()`: Calculates the precision of the results for each rank. It sums the precision values and divides them by the relevant images found
- `MeanAPK()`: averages the AP@K across all queries


##### Evaluation

Recall counts the relevant images found in the first `k` results. AP also takes into consideration their ranking in the results. 

Search time excludes the sift extraction, the kmeans training and index constructions, along with the evaluation and output writing.


### Experimentation

We developed an experimentation script with the assistance of an LLM to automate experiment runs on the validation set using our predefined parameters. We chose 2 parameters to change and we run a total of 25 experimental runs for each search method, using 5 variations of each chosen parameter. 

The results were then reviewd and used to select the configuration of running with the test set. 