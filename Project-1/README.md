# K23g: Software Development for Algorithmic Problems
## 1st Programming Assignment: Image Retrieval Using Vector Representations (Bag-of-Visual-Words / BoVW)

**Students:**
* Georgios Betkas (sdi2000143)
* Evangelos Karounos (sdi2300066)

## Getting Started & Execution Steps

Follow the steps below to set up the environment, compile the project, and run the search or experimentation scripts.

### 1. Dataset and Cache Setup
1. Place your dataset folders (`hpatches` and `mirflickr`) inside the `data/` directory.
2. Unzip the precomputed cache files and clean up the archive:
   ```bash
   unzip data/cache/cache_files.zip && rm data/cache/cache_files.zip
Note: We could use binary files but we weren't comfortable with them and because we didn't want to use AI for extreme optimizations, we decided as a team to zip the cache files. Even though at first we managed to push the cache files and centroids in github, a warning occured due to the size 77MB. Thus we zipped the cache folder reducing the size to around 22MB which is in range of the upper limit for github 50MB.

3. Compile the project using the provided make command:
   ```bash
   make
Note: Our Makefile does not use explicit optimization flags (such as -02 or -O3), as we wanted to ensure compatibility. Consequently, the initial creation of BoVW cache files and centroids may take a bit longer.

4. You can execute the search executable with your desired arguments. For example:
    ```bash
    ./search -hp data/hpatches/ -mir data/mirflickr/ -split data/split.txt -vocab 256 -S 500 -D 10000 -set validation -o output.txt -ivfflat -kclusters 100 -nprobe 10 -seed 0
Tip: You can use the -recompute flag if you want to bypass loading from the cache file and force the recomputation of BoVW features or centroids.

5. To run the experimentation script and generate a summary of runs (stored in /results/summary.csv
   ```bash
   ./run_experiments

## Explanation of Solution, Description of Functions and Algorithmic Choices 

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
- `SaveBoVWCacheTxt()`: Saves the computed BoVW feature vectors of queries and database images (along with their dimensions, image IDs, and set types) into a formatted text cache file under data/cache/.

- `LoadBoVWCacheTxt()`: Efficiently parses an existing BoVW cache text file, validates dimensions and counts, and populates the query and database structures in memory to bypass redundant SIFT extraction and histogram generation across runs.

### Image Vector

- `Image()`: Constructs an image with it's ID, dataset and kind
- `CreateImageVector()`: Assigns every SIFT descriptor to it's nearest center and builds a histogram. Then applies the formula to normalize it and get the image vector
- `getter functions`: Return the saved images information
- `setter function`: Save the image vector to the image object
- `euclidean_distance()`: Calculates the Euclidean distance between two image vectors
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

- `store()`: Calculates and saves the distance from the given query to every database image
- `search()`: Returns up to 10 nearest images using `partial_sort`, a useful function from algorithm header part of STL library.

We calculate the Euclidean distance from the query to every given database image and we store each distance with the image id. Then, we use partial_sort to return the top 10 nearest images.

### LSH Searcher

- `LSHSearcher()`: Initializes the random hash functions
- `computeID()`: Computes the hash id of a vector for a given hash table
- `buildIndex()`: Adds every database image to the specified bucket of each hash table
- `search()`: Collects all the candidates with the same hash id as the query and calculates their distances to return the top 10 results

We create `L` hash tables, using a combination of `k` random projection has functions. Every database image is then added to one bucket per table, along with it's hash id. In the search() function we get every bucket entry that has matching combined hash id with the query. We use an `unordered_set` to remove duplicate candidates. We also only calculate the exact distances for these candidates and we return up to 10 results with partial_sort

### HypercubeSearcher

- `HyperCubeSearcher()`: Initializes the random projections, bit maps and vertex buckets
- `computeVertex`: Maps a vector to a binary vertex to store previous hash-to-bit mappings
- `buildIndex()`: Adds every database image to its vertex bucket
- `getHammingNeighbors()`: Generates vertexes at a specified Hamming distance multiple times
- `search()`: Accesses vertexes in ascending Hamming distance, getting at most `M` imagaes and `probes` vertices. It then returns up to 10 results using `partial_sort`    

We map every image vector to a binary vertex using random projections and hash-to-bit maps. Every vertex has a bucket with the indexes of its database images. We then start searching at the querys vertex and we inspect other verices based on their Hamming distance. The neighbours of each vertex are construced again and again by flipping the combinations of bits. 


### IVFFlat

- `IVFFlatSearch()`: Stores the cluster, probe and seedcount
- `buildIndex()`: trains the centers on a random sample of ~sqrt(n) database vectors. Then assigns every vector to the nearest center and saves it's index in an inverted list
- `search()`: selects the nearest nprobe lists and calculates the vector distances to their images. Then it returns up to 10 results

We train the coarse centers usng k-means on a random ~sqrt(n) sample of database vectors. We then assign each database image to its nearest center. We store image ids in inverted lists and for each query we get the `nprobe` nearest centers to examine their lists. We return up to 10 results using partial_sort

### IVFPQ

- `IVFPQSearch()`: Stores the cluster, probe and seedcount along with the PQ parameters
- `buildIndex()`: it creates the inverted lists and then gets each images residual from it's assigned center. They are then split into `M` subvectors and used to train a codebook for every subvector posiion, with up to `2^nbits` centers. It saves the resulting codeword indexes for each image
- `vectorDistance()`: gets the EUclidean distance of the image vectors
- `search()`: Selects the nearest inverted lists and calculates the residual of a query for each list. Then we build a lookup table containing the distances of the images to the codebook centers. We then return the results.

We follow the same principle as in the IVFFlat implementation to construct the inverted lists. We then subtract from every database image, it's assigned center to get the residual vector. Then every residual is divided into `M` equal-sized subvectors. For each one of them , we train a codebook with `2^nbits` centers using the subvectors of all database images. Each image is then represented by `M` codeword ids. 

In the search(), we calculate the querys residual for every given ivf list. We then build a lookup table with the squared distances from the query subvectors to the codewords. They are calculated by summing the entries given by their stored codes. The lookup table is resused for all candidates to avoid calculating distances in full scale. 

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

We developed an experimentation script with the assistance of an LLM (gemini) to automate experiment runs on the validation set using our predefined parameters. We chose 2 parameters to change and we run a total of 25 experimental runs for each search method, using 5 variations of each chosen parameter. 

The results were then reviewed and used to select the configuration of running with the test set. Best parameters chosen are stored in the /results/best_params.txt for each algorithm. 

We put all the details of each execution(experiment) in a /results/summary.csv, from which we compare mostly the mAP@10 but also R@10 and avg query time. The most important though is mAP@10 because it gives us a good estimation about the overall quality of the result in comparison with the time taken (average search time).
