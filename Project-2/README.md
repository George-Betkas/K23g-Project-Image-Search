# K23g: Software Development for Algorithmic Problems
## 2nd Programming Assignment: Geometric Verification and Image Reranking with SIFT and RANSAC


**Students:**
* Georgios Betkas (sdi2000143)
* Evangelos Karounos (sdi2300066)

## Getting Started & Execution Steps

Follow the steps below to set up the environment, compile the project, and run the verify or experimentation scripts.

### 1. Dataset setup

1. Place the datasets (`hpatches` and `mirflickr`) and the `split.txt` file under `data/`. For example, the program expects the following paths:

```text
data/split.txt
data/hpatches/v_bird/1.ppm
data/hpatches/v_bird/2.ppm
data/hpatches/v_bird/H_1_2
data/mirflickr/im123.jpg
```


2. Unzip the precomputed cache files and clean up the archive:
   ```bash
   unzip data/cache/cache_files.zip && rm data/cache/cache_files.zip
   ```

We use three cache directories
`data/centroids/` : This contains the visual vocabulary from the training descriptors, stored in .txt files.
`data/cache/` : Stores the BoVW vectors for a given  configuration, stored in .txt files.
`data/sift/` : Stores the dimensions, keypoint coordinates and SIFT descriptors for each image, in .bin files.

**Note on the use of binary files**: In the first assignment we avoided binary files as we were not sure how to utilize them correctly. For this assignment, the size of sift cache files was getting too large to handle, as we could have thousands more data than BoVW from certain images. Thus, we looked further into binary files and decided to use them to minimize the file size of sift cache. We also improved them more by saving the data with the simplest data type as possible (uint8) for this structure and then we load them as doubles preserving the accuracy and quality of the data for reducing more the size of the sift file from 18GB to around 500 MB!
 

3. Compile the project using the provided make command:
   ```bash
   make
   ```

4. You can execute the verify executable with your desired arguments. For example: 

   ```bash
    ./verify -hp data/hpatches -mir data/mirflickr -split data/split.txt \
    -exact -vocab 256 -S 2000 -D 1000 -set validation \
    -C 50 -rho 0.8 -tau 3 -T 2000 -p 0.99 -adaptive 1 \
    -seed 0 -o output.txt
   ```
Tip: You can use the -recompute flag if you want to bypass loading from the cache file and force the recomputation of BoVW features, centroids and sift data.

5. To run the experimentation script use (includes both validation and test):
   ```bash
   ./run_experiments_2
   ```
Tip: In order to run the experiment script, while there is already a results folder, you have to run the following command:

   ```bash
   rm -rf results/
   ```
## Estimated Execution Time

Running the experimentation script can take several hours,
mainly due to the computational cost of SIFT matching and RANSAC.

| Experiment Stage | Number of Experiments | Estimated Time |
|------------------|-----------------------|----------------|
| Validation       | 22                    | ~1.5 hours     |
| Test             | 60                    | ~5 hours       |
| Total            | 82                    | ~6.5 hours     |

These execution times are based on our experimental runs.
Actual execution times may vary depending on the hardware,
available memory, and whether the required cache files
have already been generated.

## Explanation of Solution, Functions and Algorithmic Choices

### Read HPatches Data

We reorganized the image loading so that in the training, BoVW construction and geometric verification can use the same functions.

- `ResolveImagePath()` : It converts an image id into its path. 
- `EnsureSiftLoaded()` : First it checks whether the `Image` object already holds its features. Otherwise, it tries the binary cache. If it needs to extract the features, it loads the original image, computes SIFT and saves the result.
- `GetHPatchesTrainingDescriptors()` : Visits the training sequences and samples up to `S` descriptors per image.
- `SaveBoVWCacheTxt()` and `LoadBoVWCacheTxt()` : Writes and reads image IDs, dataset information and BoVW vectors for the queries and the database.
- `SaveSiftCache()` : Writes the image width, height, keypoint count and its descriptors as uint8 if possible for less size in disc (optimized).
- `LoadSiftCache()` : Reads the same fields back into the `Image` object casting the values to doubles without losing accuracy (optimized).

### Image Vector

**Change from the first assignment.** We removed the old `Desc` struct because it only wrapped a `vector<double>`. Keeping both representations made it harder to follow which value a function expected. We now use `vector<double>` for one descriptor and `vector<vector<double>>` for descriptors or centroids. We updated the functions that pass these values between feature extraction, vocabulary training and histogram construction.

We added a separate `SiftData` struct because it represents the full data of an image, the coordinates of one keypoint and its descriptors. 

- `Image()` : Initializes the ID, dataset and kind.
- `findSIFTdata()` : Reads the grayscale image, records its dimensions, extracts SIFT and stores each keypoint together with its descriptors.
- `CreateImageVector()` : Assigns every SIFT descriptor to it's nearest center and builds a histogram. Then applies the formula to normalize it and get the image vector
- `euclidean_distance()` : Calculates the Euclidean distance between two vectors.
- `getImageId()`, `getDataset()` and `getKind()` : Return image metadata. 
- `getImageVector()` : Returns the BoVW histogram
- `getImageData()` : Returns the Sift Data.
- `getWidth()` and `getHeight()` : Provide the query dimensions for corner evaluation.

### DLT 

- `createT()`: Builds the 3×3 normalization matrix from the centroid coordinates and the scale factor.
- `normalizePoints()`: Centers the points of each image at the origin and scales them so their mean distance from the origin is √2. Stores a separate transformation for each image.
- `buildDLTMatrix()`: Builds the DLT matrix from the normalized points. Each correspondence adds two rows (each equation for x and y respectively), giving a matrix of size `2m × 9` for `m` matches.
- `computeHomography()`: Normalizes the points, builds the DLT matrix and calls `computeNullSpace()`. Arranges the nine coefficients into a 3×3 homography, checks its validity  with `svd.isInvertible(H)` and converts it back to the original coordinates.

### SVD Implementation

- `computeNullSpace()`: Checks that the DLT matrix has nine columns, 8 rows and finite values, then computes its SVD using Eigen's `JacobiSVD` with `ComputeFullV` by declaring a static matrix 8x9 else we allocate it dynamically in the heap. Returns the last column of `V` as the vector of nine homography coefficients.

- `isInvertible()`: Checks if matrix is invertible by evaluating the singular values and using the comparison formula with the error:
```cpp
(s(2) / s(0)) > eRank
```

### RANSAC Implementation

- `findmatches()`: Finds the two nearest candidate descriptors for each query descriptor using squared Euclidean distances. Applies the Lowe ratio test with `rho²` and stores the coordinates of each accepted match.
- `getMatchCount()`: Returns the number of matches accepted by the Lowe ratio test.
- `findSampling()`: Randomly selects four distinct matches and stores their query and candidate coordinates in two corresponding point vectors. We used the shuffle method at first, but we changed to the current one to save time from shuffling all descriptors every time.
- `isSampleDegenerate()`: Checks whether a four-point sample is degenerate or not. We apply this check to the points in both images before estimating a homography.
- `reprojectionError()`: Projects a query point using the estimated homography with a scale-aware denominator guard (`h2Limit * pNorm`) and computes its Euclidean reprojection error in pixels against the matched candidate point. Returns `-1.0` if the projection is invalid/non-finite or if the squared error reaches the outlier threshold (`tau2`), computing `sqrt` only for inliers.
- `computeMedian()`: Sorts the inlier reprojection errors and returns their median.
- `selectBest()`: Keeps the valid model with more inliers. If the counts are equal, it keeps the model with the smaller median inlier error.
- `adaptiveLimit()`: Uses the best inlier ratio found so far and the probability `p` to reduce the maximum number of RANSAC trials if possible.
- `refitHomography()`: Recomputes the homography using all inliers of the best model, then checks all accepted matches again to obtain the final inlier count and median error.
- `compareImages()`: Runs matching, sampling, model selection and refitting for one query-candidate pair. On success, it stores the final homography, inlier count and median error and returns `true`.


**Matching optimization.** 

`with AI assistance for the optimized version that reduces total execution time by at least 30%`
Instead of computing pairwise 128-D distances in nested loops, `findmatches()` packs descriptors into contiguous `RowMajor` Eigen matrices (`n × 128`) and evaluates squared Euclidean distances via `||a - b||² = ||a||² + ||b||² - 2(a · b)`. Squared norms and `Bᵀ` are precomputed once, and dot products are computed in blocks of 128 query descriptors using Eigen matrix multiplication (`noalias()`) into a single reusable buffer—leveraging SIMD/cache locality without allocating a full `n1 × n2` matrix. Lowe's ratio test is then applied directly on squared distances using `rho²`, eliminating all `sqrt` calls.


### Recall Implementation

- `getHPatchesImageIds()`: Gets the 5 relevant image ids from the query's path in hpatches folder.
- `RecallK()`: Calculates the fraction of relevant images found withing `k` results. We use an unordered_set to avoid counting the same image twice.
- `MeanRecallK()`: Gets the average Recall@K of all queries
- `APK()`: Calculates the precision of the results for each rank. It sums the precision values and divides them by the relevant images found.
- `MeanAPK()`: averages the AP@K across all queries.
- `comesFirst()`: Ranks the candidate with more inliers first. If both candidates have the same number of inliers, it prefers the one with the smaller median reprojection error.
- `rerankCandidates()`: Sorts the candidates using `comesFirst()` and copies their search results into the new ranking. Uses `stable_sort` to preserve the original retrieval order if the criteria match the original.
- `computeCornerError()`: Projects the four corners of the query image through both `H` and `Hgt` with input, finiteness, and scale-aware denominator (`1e-12 * ||row2|| * ||p||`) checks, returning their mean Euclidean pixel distance or `-1.0` on any invalid projection.


##### Evaluation

We compare the original ranking with the ranking after RANSAC using Recall@5, Recall@10 and mAP@10. Every query has five relevant images. Recall measures how many of them appear in the first `k` results, while AP also takes their positions into account. We ouput the results overall and separately for illumination and viewpoint sequences.

We evaluate homography accuracy for relevant images retrieved in the top `C`. For every valid homography, we project the four corners of the query using both the estimated homography and the HPatches ground truth, then calculate the mean distance between them. An estimate is accurate when its corner error is below 5 pixels. Both the valid and accurate homography rates use all 115 relevant pairs in the split as their denominator. The mean corner error includes only valid estimates.

We measure candidate retrieval and geometric verification separately in milliseconds per query. Verification includes SIFT matching, RANSAC and reranking.

### Experimentation

We developed `run_experiments_2.cpp` with LLM assistance to automate the experiments. During validation, we use Exact Search to isolate the effect of the geometric verification parameters (`rho`, `tau`, `T`) from ANN approximation error and index randomness. It guarantees identical, deterministic `Top_C(Q)` candidate lists across all tested configurations, maximizes relevant pairs available for homography evaluation, and prevents biasing the selected parameters toward a specific approximate index before holding them fixed on the test set.

All experiments use `vocab=256` and `S=2000` (the best BoVW configuration from the first assignment), along with `p=0.99`, `adaptive=1`, and `seed=0`.

The script runs **22 validation experiments** with Exact Search (`-exact`), `C=50`, and `D` in `{1000, 10000}`. It evaluates **11 verification configurations**—a baseline (`ID 1`: `rho=0.8`, `tau=3` pixels, `T=2000`) plus 10 additional combinations randomly sampled (using a fixed seed `42`) from the parameter grid:
- `rho`: `{0.6, 0.7, 0.8, 0.9}`
- `tau`: `{2, 3, 4, 5}` pixels
- `T`: `{500, 1000, 2000, 4000}` trials

The sampled configurations are stored in `results/validation/configs.txt`. Each run writes its full per-query and aggregate output to `results/validation/exact/id<ID>_D<D>_C<C>.txt` (first writing to a `.tmp` file and renaming only after parsing and validating all 23 queries and summary metrics). The script aggregates `Overall`, `Illumination`, and `Viewpoint` rows—including `UnderC`, the number of queries returning fewer than `C` candidates—into `results/validation/summary.csv`, and averages each configuration across `D=1000` and `D=10000` in `results/validation/comparison.csv`. To select the final configuration, it chooses the fastest setup (lowest mean `AverageTotalTimeMs`) whose mean `After-mAP@10` is within `0.005` of the highest observed mean `After-mAP@10` (breaking ties by higher `After-mAP@10`) and saves it to `results/best_params.txt`.

For the final evaluation, we keep the selected configuration fixed and run it on the test set across all five retrieval methods, four distractor sizes `D` in `{1000, 5000, 10000, 25000}`, and three candidate list sizes `C` in `{20, 50, 100}` (**60 test runs** in total):
- `exact`: `-exact`
- `lsh`: `-lsh -k 4 -L 8 -w 0.25`
- `hypercube`: `-hypercube -kproj 10 -M 1000 -probes 40 -w 0.25`
- `ivfflat`: `-ivfflat -kclusters 16 -nprobe 4`
- `ivfpq`: `-ivfpq -kclusters 16 -M 64 -nprobe 4 -nbits 8`

Detailed outputs are saved under `results/test/<method>/id<ID>_D<D>_C<C>.txt`, with test metrics collected in `results/test/summary.csv` and all validation and test runs combined in `results/summary.csv`.

### Use of AI Tools

We used AI assistance to reorganize the HPatches loading code and avoid extracting SIFT features repeatedly for the same image. `ResolveImagePath()` finds the image file from its ID, while `EnsureSiftLoaded()` checks whether the features are already in memory or available in the cache before extracting them.

We also used AI assistance to implement `SaveSiftCache()` and `LoadSiftCache()`. In the first assignment, we stored BoVW vectors in text files and compressed the cache for distribution. For this one, we used binary storage because a single image can contain thousands of SIFT keypoints. Also we used an optimized technique for storing the image data using uint8 when applicable for less storage allocation. This way, we were able to dramatically reduce the size of the `data/sift` from 18GB to around 500 MB.

We also used AI assistance to write the experiment runner script.
