# News

## *Version 0.12.3*

- Modifications
    - Code cleaning.


## *Version 0.12.2*

- Modifications
    - Manage update to NearestNeighbors 1.0
    - Internally, function 'inv' is not used anymore. Replaced by Cholesky factorizations, 
        or left or right divisions.
    - In probabilistic discriminations (LDA, etc.), log-densities are now firstly computed 
        and then the log-sum-exp trick is used to compute posteriors (prevent underflows 
        and overflows when exponentials).
    - Code cleaning.


## *Version 0.12.1*

- News
    - **protoplsqda** Averaging prototype PLSQDA models.
    - **clustplsqda** Clustered PLS-QDA.

- Modifications
    - Code cleaning.


## *Version 0.12.0*

- Breaking changes 
    - Major internal changes for column centering and scaling. 
        Among new things, there are:
        - For regression, X and Y are can be scaled independently.
        - For mutibloc methods, the blocks can scaled independently.
        See the helps of the functions.  
    - Functions implementing kernel regressions and discrimination: symbol values in argument
        'kern' has changed (see the help pages).
    - Functions **mwplsr**, **mwplsqda**: Internal changes, more compact outputs.

- Modifications
    - Code cleaning.


## *Version 0.11.3*

- News
    - Function **getind**: Return the indexes found in a vector of values existing in another vector. 
    - Function **mwplsqda**: Discrimination by moving window PLS-QDA (MWPLS-QDA).
    - Function **sampclapct**: Build training vs. test sets using a stratified (proportion) sampling.
    - Functions **soplsrda**, **soplslda**, **soplsqda**, **soplskdeda**: SO-PLSDAs.
    - Macro **@in**: Determine whether items of a vector is in a given collection.

- Modifications
    - Function **mwplsr**: add of argument 'score'.
    - Function **mwplsr** and **viperm!**: add of argument 'group'.
    - Bug correction in macro **@pars**.  
    - Code cleaning.


## *Version 0.11.2*

- Modifications
    - Code cleaning.
    - Knn-Lwplsda functions: Correction of the structure of the returned output 
        (a previous change made that case 'nlvdis = 0' was not working anymore;
         works now), and scaling condition in predict (works now). 


## *Version 0.11.1*

- News
    - Function **corvar**: Correlations to a reference variable in a matrix.

- Modifications
    - Code cleaning.

## *Version 0.11.0*

- News
    - Function **occmwpls**: Occ by oving window Pls.    
    - Function **mwplsr**: Moving window PLSR (MWPLSR).    
    - Function **durbinw**: Return the Durbin-Watson statistic. 
    - Function **coefmatb**: Build a matrix of b-coefficients of a LV-based model, 
        for a given Y-variable.
    - Function **vi_baggr**: Out-of-bag permutation variable importance.
    - Function **viperm!**: new argument 'perm' and method. 

- Breaking changes
    - Internals of Occ functions have changed (the methods are the same but many changes
        in output names) 
    - Variable importance functions: output 'imp' was renamed to 'vi'.
    - Functions *umap* and *viperm!*: argument 'psamp' renamed to 'psamprow'.
    - Function *isel!* was removed.

- Modifications
    - Code cleaning.

## *Version 0.10.4*

- Modifications
    - **ensure_mat**: type extensions including Missing. 
    - Code cleaning.

## *Version 0.10.3*

- Modifications 
    - Correction of type inconsistency in function **Dmkern**.
    - Code cleaning.

## *Version 0.10.2*

- News
    - Function **occmwpca**: One-class classification (OCC) by moving window Pca (MWPCA).

- Modifications
    - Functions **outsd**, **outod**, **outsdod**, **occsd**, **occod**, **occsdod**, 
        **occdds**: new argument 'nlv' is allowed.   
    - Code cleaning.

## *Version 0.10.1*

- News:
    - Functions **kurtv**, **colkurt**: Excess kurtosis.
    - Functions **entrv**, **colentr**: Differential entropy. 
    - Functions **quantv**, **colquant**: Quantiles.
    - Function **repc**: Center the columns of a matrix by group.

- Modifications
    - Output of function **tab** has been modified due to updates in outputs '.keys' and '.vals' of Dict
        objects in Julia. Function **tab** being used as internal function by many discrimination functions, 
        the update generated breaking codes. 
    - Code cleaning.


## *Version 0.10.0*

**Warning:** Major **breaking changes** have been made in this version compared to versions 0.9s, 
in particular in functions having arguments 'nlv' (latent variables) and 'lb' (ridge).  

- Breaking changes:
    - All functions using a class membership variable (e.g., functions for discrimination):
        this variable must be a 'Vector{String}'. 
    - All functions having arguments 'nlv' or 'lb': **deep** restructuration of functions *transf*, *coef* 
        and *predict* to improve code consistency. The syntax concerning arguments 'nlv' and 'lb'
        in *transf* and *predict* has changed. See examples of the new code in function helps.
    - In all functions, argument 'scal' of colums scaling (when present) has changed. It is not a 
        Boolean-type anymore. It was replaced by a Symbol type: choice between several types of scaling 
        is now allowed.
    - MLR functions: Functions other than **mlr** were removed.
    - Function **mbpca** renamed to **cpca**.
    - Function **aov1**: syntax changed.
    - Function **aggstat**: arguments 'sel' and 'group' changed.
    - Fonction **sampdf**: remabed tp **sampdatf**.
    - Function **waldtest**: arguments' order changed.
    - Fuction **rclustplsr** temporary removed.
    - Package UMAP updated to 0.3
    - Recoding functions have changed.

- News:
    - Function **boxcox**: Estimate the parameter of the Box-Cox power transformation.
    - Function **pcout**: Pcout algorithm for outlier identification in high dimensions *Filzmoser et al. 2008*.

- Modifications
    - Code cleaning.


## *Version 0.9.7*

- News:
    - Functions **msc** and **emsc**: Multiplicative scatter correction.
    - Function **matWc**: Within-class (corrected) covariance matrices.
    - Function **hotelling**: Two-sample Hotelling's T-squared test.
    - Function **occdds**: One-class classification (OCC) using DD-Simca.
    - Function **clustplsr** Clustered PLSR.

- Modifications
    - Improvement of outlierness and OCC functions.
    - Tuning function **gridscore** and **gridcv**: accept pipeline models.  
    - Add argument 'seed' in functions 'sampbag' and 'baggr'.
    - Code cleaning.


## *Version 0.9.6*

- News:
    - Functions **baggr**, **sampbag**: bagging regression.
    - Function **manova**: MANOVA.
    - Function **decompx**: Decomposition of a matrix by orthogonal projection on experimental factors.
    - Function **asca**: ANOVA Simultaneous Component Analysis (ASCA)
    - Function **emm**: Estimated marginal means (EMMs).
    - Function **waldtest**: Wald or F test for model coefficients.
    - Function **wilks**: Compute statistics for multivariate tests.
    - Function **expand_grid**: Build a dataframe with all the combinations of the entered parameter values.
    - Function **protoplsr**: Averaging prototype PLSR models (built on the neighborhood of prototype observations).
    - Function **rclustplsr**: Random clustered PLSR.

- Modifications
    - Code cleaning.


## *Version 0.9.5*

- News:
    - Functions **norm2v**, **colnorm2**, **rownorm2**. 

- Modifications
    - Function **plotsp**: Argument 'label' was added (see example).
    - Internal function **mweight** replaced by function **pweight**, and type 'Weight' replaced by type
        'StatsBase.ProbabilityWeights'. 
    - Internal functions **rweight** and **cweight** replaced by functions **fweightr** and **fweightc**. 
    - Internal functions **euclsq**, **mahsq** and **mahsqchol** replaced by functions **eucl2**, **mah2** and **mah2chol**.
    - Code cleaning.

## *Version 0.9.4*

- News
    - Function **predictcv**: Return the data and predictions from a cross-validated model.

- Modifications
    - Code cleaning.


## *Version 0.9.3*

- Modifications:
    - ↑ UMAP v0.1.11 ⇒ v0.2.0.
    - Code cleaning.


## *Version 0.9.2*

- News
    - Functions of distance-based local models (e.g., **lwplsr**): Argument 'store' was added, allowing to return the local 
        models fitted on the neighborhoods.

- Modifications
    - Code cleaning.
    - DA functions: the effect of argument 'prior' was homogenized.
    

## *Version 0.9.1*

- News
    - **rweight**, **cweight**: Weight each row or column of a matrix (**rweight** replaces the previous 
        working function **fweight**).
    - **expand_tab2d**: Recode a contingency table (2-D) in a dataframe of two categorical variables.
    - **mbin** Build histogram-bin intervals.
    - **tabcont** Tabulate a continuous variable.

- Modifications
    - Code cleaning.


## *Version 0.9.0*

- Breaking changes changes
    - All the PLS-based DA methods: output 'fitm' has been split into 'fitm_emb' (the embedding model) and 
        'fitm_da' (the DA models for each number of latent variables). This was done to simplify the code.

- News
    - **getknn** Cosine distance was added.
    
- Modifications
    - Code cleaning.


## *Version 0.8.14*

- Modifications
    - Compat extension to 0.33 for StatsBase (for compatibility with some external packages such as 
        ManifoldLearning).


## *Version 0.8.13*

- News
    - **covsel** Variable (feature) selection from partial covariance (Covsel).

- Modifications
    - Code cleaning.


## *Version 0.8.12*

- Modifications
    - Argument 'seed' added to the sampling functions.
    - Function **samprand**: now allows sampling of groups of observations.
    - Code cleaning.  


## *Version 0.8.11*

- Modifications
    - Functions **aggstat**: keyword argument 'varx' renamed to 'sel'.
    - Functions **aggstat**, **tab**: keyword argument 'vary' renamed to 'groupby'.
    - Code cleaning.  


## *Version 0.8.10*

- News 
    - Functions **outsd**, **outod** and **outsdod**: Compute a SD, OD and SD-OD outlierness.
    - Functions **occknn**, **occlknn**: One-class classification (OCC) using kNN and local kNN distance-based outlierness.
    - Functions **plotxyz**: 3-D x-y-z scatter plot.
    - Function **plotlv**: Matrix of 2-D plots of successive latent variables (PCA, PLS, etc.).

- Modifications
    - Code cleaning.  


## *Version 0.8.9*

- News 
    - Function **outknn**: Compute a kNN distance-based outlierness.
    - Function **outlknn**: Compute a local kNN distance-based outlierness.

- Modifications
    - Code cleaning.  


## *Version 0.8.8*

- Modifications
    - In DA functions, the default value of argument 'prior' has been set to ':prop'
        (instead to ':unif'). For highly unbalanced classes, it may be recommended to set 
        'prior = :unif' when using the functions. 
    - Code cleaning.  


## *Version 0.8.7*

- News
    - Function **aggmean**: Compute column-wise means by class in a dataset.
    - Function **getind_uniq**: Find the indexes making unique the IDs in a ID vector.
    - Function **mae**: Compute the mean absolute error.
    - Function **rmseprel**: Compute the relative RMSEP.

- Modifications
    - Code cleaning.  


## *Version 0.8.6*

- News
    - Functions **@pmod**, **@names**, **@pars**, 
        **@plist**, **@type**.

- Modifications
    - Code cleaning.  

## *Version 0.8.5*

- Modifications
    - Multiblock functions: Improvement of the internal code and **summary**,
        and allowing gridscore and gridcv.
    - Code cleaning.  

## *Version 0.8.4*

- Modifications
    - **interpl**: update to be consistent with DataInterpolation.jl.
    - Code cleaning.  

## *Version 0.8.3*

- Modifications
    - **spca** and **spcr** were improved.
    - Code cleaning.  

## *Version 0.8.2*

- Modifications
    - Code cleaning.  

## *Version 0.8.1*

- Modifications
    - A bug was inserted in **spca** incidentally between v0.7.0 and v0.8.0. 
    Corrected now.  

## *Version 0.8.0*

- Breaking changes
   - Object 'P' when representing matrix of laodings in Pca, Pls etc.:
   renamed to 'V'  in the code of functions and their outputs.

- Modifications
   - **spca**  and **spcr** were improved.
    - Code cleaning.  

## *Version 0.7.0*

- Breaking changes
    - **dummy**: To improve time computations, the output 'Y' is now a BitMatrix.
    - **fweight**: remaned to **wdis**.
    - **iqr**: renamed to **iqrv**.
    - **mad**: renamed to **madv**.
    - **normw**: renamed to **normv**.
    - **fweightdis**: renamed to **wdis**.
    - **plotgrid**: argument 'title_leg' renamed to 'leg_title'.
    - **talworth**: renamed to **wtal**.
    - **wdist**: renamed to **winvs**.
    - Sparse Pca/Pls regression & discrimination:
        - **splskern**: renamed to **splsr**.
        - Argument'meth' has changed.

- New
    - **fweight**: Weight each row of a matrix.
    - **sumv**, **meanv**, **stdv**, **varv**: Vector operations.
    - **frob2**: Square of the Frobenius norm of a matrix.
    - **spcr**: Sparse PCR.

- Modifications
    - Code cleaning.  

## *Version 0.6.2*

- Modifications
    - Correction of a bug in function **tab**  introduced in 0.6.1
    (unfortunate changes in the mutiple dispatch, that impacted DA functions). 
    - Code cleaning.  

## *Version 0.6.1*

- New
    - **convertdf** Convert the columns of a dataframe to given types.
    - **parsemiss** Parsing a string vector allowing missing data.
    - **recod_miss** Declare data as missing in a dataset.

- Breaking changes
    - **miss**: renamed to **findmiss**.
    - **tabdf**: renamed to **tab**.
    - **aggstat**, **tabdf**: arguments 'groups' and 'vars' renamed to 'vary' and 'sel'.

- Modifications
    - Code cleaning.    
    
## *Version 0.6.0*

**Warning:** Major breaking changes.
The function **model** of the embedded syntax has been removed. The reason is: this function was frequently entering in conflict with the variable-name 'model' used 
in many scripts built from other machine learning packages (Flux.jl, LearnAPI.jl, etc.).
Sorry for any inconvenience.

The previous syntax (<= 0.5.3):

*mod = model(plskern; nlv = 10)*

*fit!(mod, X, Y)*

is now written (see README):

*model = plskern(nlv = 10)*  # 'model' is now a variable (object) whose name can be changed 

*fit!(model, X, Y)*

or equivalently

*nlv = 10*

*model = plskern(; nlv)*

*fit!(model, X, Y)*

- New
    - **umap**: new argument 'psamp'.

- Breaking changes
    - **sampdf**: argument 'msamp' renamed to 'meth'.
    - Output 'fmpls' renamed to 'fitm_emb' in PLSDA functions.
    - Functions **dtlo**, **dtpol**, **dtasls**, **dtarpls*, **dtairpls** 
        renamed to **detrend_lo**, **detrend_pol**, **detrend_asls**, **detrend_arpls**, 
        **detrend_airpls**.
    - Argument and object 'fun' has been renamed 'algo' everywhere.
    - Object 'fitm' has been renamed 'fitm' (fitted model) everywhere.

- Modifications
    - Code cleaning.


## *Version 0.5.3*

- New
    - **loessr** Compute a locally weighted regression model (LOESS)
        (with package Loess.jl).
    - **dtlo** Baseline correction of each row of X-data by LOESS regression.

- Breaking changes
    - **detrend**, **asls**, **airpls**, **arpls**: renamed to 
        **dtpol**, **dtasls**, **dtairpls**, **dtarpls**.

- Modifications
    - Code cleaning.

## *Version 0.5.2*

- Modifications
    - **airpls**: Correction of the termination criterion.

## *Version 0.5.1*

- New
    - Baseline correction of each row of X-data by
        - **asls**  asymmetric least squares algorithm (ASLS).
        - **airpls** adaptive iteratively reweighted penalized least squares algorithm (AIRPLS).
        - **arpls** asymmetrically reweighted penalized least squares smoothing (ARPLS).

- Breaking changes
    - Function **defpar** renamed to **default**.

- Modifications
    - Code cleaning.

## *Version 0.5.0*

- New
    - The management of the arguments of the functions has been deeply modified. 
    The unique container 'Par' has been removed, and replaced by independent 
    containers between functions or groups of functions (eg. 'ParPca').
    - **defpar** Display the keyword arguments (with their default values) of a function.
    - **umap**: UMAP: Uniform manifold approximation and projection for 
    dimension reduction (uses package **UMAP.jl** added as dependence).

- Breaking changes
    - Argument 'nlvdis' removed from **knnr** and **knnda** (there is no possible dimension 
        reduction anymore).
    - Renaming of functions:  
        - **findindex** to **recod_catbyind**.
        - **recodcat2int** to **recod_catbyint**
        - **recodnum2int** to **recod_numbyint**
        - **replacebylev** to **recod_catbylev**
        - **replacebylev2** to **recod_indbylev**
        - **replacedict** to **recod_catbydict**
        - **treer_dt**, **treeda_dt**, **rfr_dt**, **rfda_dt** to **treer**, **treeda**,
            **rfr**, **rfda**.   
    - **rp** : argument 'mrp' renamed to 'meth'.
    - **rpmatli**: argument 's_li' renamed to 's'.
    - **spca**, **splskern** : argument 'msparse' renamed to 'meth'.

- Modifications
    - Code cleaning.

## *Version 0.4.3*

- New
    - **outeucl**: Outlierness from Euclidean distances to center.
    - **talworth**: Weight function.
    - **pcapp**, **pcapp!**: Robust PCA by projection pursuit. 
    - **pcaout**, **pcaout!**: Robust PCA using outlierness.
    - **plsrout**, **plsrout!**: Robust PLSR using outlierness.

- Breaking changes
    - **stah**: Renamed to **outstah** and improved. 

- Modifications
    - Code cleaning.

## *Version 0.4.2*

- New 
    - **sampwsp**: Build training vs. test sets by WSP sampling.

- Modifications
    - Code cleaning.

## *Version 0.4.1*

- Breaking changes
    - **savgk**: order of arguments have changed. 

- Modifications
    - Code cleaning.

## *Version 0.4.0*

**Warning:** Major breaking changes with versions 0.3. The embedded syntax 
has changed, with the use of the new function **model**:
    - 'model = plskern(; nlv = 15)' is now writen as 'model = mod_(plskern; nlv = 15)'. 

- Modifications
    - Code cleaning. The examples in th the function help pages have 
    been corrected from typing errors. 

## *Version 0.3.7*

- New 
    - **aggsum**: Compute sub-total sums by class for a categorical variable.
    - **findindex**: Replace a vector containg levels by the indexes of a set of levels.
    - **getknn**: Add of angular and correlation distances.
    - **kplslda**, **kplsqda**, **kplskdeda**: Kernel PLS-LDA, PLS-QDA, PLS-KDEDA.
    - **dkplslda**, **dkplsqda**, **dkplskdeda**: Direct kernel PLS-LDA, PLS-QDA, PLS-KDEDA.
    - **mbplslda**, **mbplsqda**, **mbplskdeda**: Multiblock PLS-LDA, PLS-QDA, PLS-KDEDA.
    - **merrp**: Mean intra-class classification error rate.
    - **pweightcla**: Compute observation weights for a categorical variable, 
        given specified sub-total weights for the classes.
    - **rownorm**: Row-wise norms.
    - **snorm**: Row-wise norming of X-data.

- Breaking changes
    - **confusion**: renamed to **conf**, and output 'accuracy' renamed to 'accpct' 
        and modified. 

- Modifications
    - FDA and predictive DA functions: improvements to better take into account 
        for unbalanced classes.
    - Code cleaning. 

## *Version 0.3.6*

- Modifications
    - Code improvement. 

## *Version 0.3.5*

- Modifications
    - Code improvement. 

## *Version 0.3.4*

- New
    - **colmed**: Column-wise medians.

- Modifications
    - Code improvement. 


## *Version 0.3.3*

- Modifications
    - Code improvement. 
    - **calds**, **calpds**: Function 'fit!' was added.
- Breaking changes
    - **rmgap**: works now with a function 'transf'. 
        Function **rmgap!** was removed.

## *Version 0.3.2*

- Modifications
    - Code improvement. 

- Breaking changes
    - **hconcat** renamed to **mbconcat**
    - **recodnum2cla** renamed to **recodnum2int**
    - **viperm!** renamed to **viperm**

## *Version 0.3.1*

- New 
    - **hconcat** Transformer contatenating multi-block X-data.
    - **blockscal** Scaling of multiblock X-data. Replace functions
        'fblockscal_...".
    - **mbplsrda** Discrimination by multiblock partial 
        least squares regression (MBPLSR-DA).

- Modifications
    - Code improvement. 
    - **mbplsr**, **soplsr** : correction when 'scal' = true.

## *Version 0.3.0*

**Warning:** Major breaking changes.
Package Jchemo has been deeply restructured, to
enable an "embedded" syntax and facilitate pipelines 
building. The previous "direct" syntax is still allowed (although arugments have changed for some functions, see the help pages) but is not favor anymore. Users who prefer the previous syntax will have to keep working with versions < 0.3.0. Sorry for any inconveniance. 

Some typing errors may have been introduced due to the 
restructuration. They will be corrected in versions > 0.3.0.

Some specific modified points are:

- In the arguments, all String types have been replaced by Type Symbol (e.g., "unif" is replaced by :unif)
- The 'weights' (row weighting in some functions, such as pcasvd etc.) argument must now be of type 'Weight', built from function 'mweight'. 
- Sampling functions 'samp...' have changed. 
- Function 'mtest' renamed to 'sampdf'.
- Functions center, scale, cscale, blockscale renamed to fcenter, fscale, etc. Alternatively, new transformers center, scale and cscale have been created.
- Functions isel and viperm remated to isel! and viperm!, and syntax changed.
- Syntax of tuning functions gridscore and gridcv
    has changed, and the functions are now genereic 
    (no need anymore to call specific functions ...lv 
    and ...lb).
- Removed function (temporary or not):
    - baggr and its utilities
    - cplsravg
    - gridcv_mb, gridcvlv_mb
    - interpl_mon
    - lwmlr_s, lwplsr_s, lwmlrda_s, lwlsrda_s 
        (since can be built from pipelines)
    - lwplsrdaavg, lwplsldaavg, lwplsqdaavg
    - mavg_runmean
    - mbunif, mbwcov
    - nsc, nscrda, nscda
    - occknndis, occlknndis
    - plsrdaavg, plsldaavg, plsqdaavg

## *Version 0.2.4*

- Modifications
    - Code improvement.

## *Version 0.2.3*

- New
    - **samprand**: Build training vs. test sets by random sampling.
    - **svmr**, **svmda**: SVM (wrappers to LIBSVM.jl) were reset in 
        the package.

- Modifications
    - **baggr** has been parallelized (multi-threading).
    - Code improvement.

- Breaking changes changes
    - **sampks**, **sampdp**, **samprand**, **sampsys**, **sampcla**: order of arguments have changed.
    - **mtest**: Arguments have changed, and function has been improved. 
    - **plotxy**: The number of methods have been reduced (for simplification). 
    The aggregated syntax (matrice with two columns as input {x,y}) is not 
    allowed anymore. 

## *Version 0.2.2*

- New
    - **@head**: macro for function 'head'.

- Modifications
    - Code improvement.

## *Version 0.2.1*

- New
    - **splsrda**: Sparse PLSR-DA.
    - **splslda**: Sparse PLS-LDA.
    - **splsqda**: Sparse PLS-QDA.
    - **splskdeda**: Sparse PLS-KDEDA.

- Modifications
    - Code improvement.
    
## *Version 0.2.0*

- New
    - **splskern**: Sparse PLSR.

- Modifications
    - Code improvement.

## *Version 0.1.24*

- New
    - **colmeanskip**, **colstdskip**, **colsumskip**, **colvarskip**: Column-wise operations allowing missing data.
    - **nsc**: Nearest shrunken centroids (NSC).
    - **nscda**: Discrimination by nearest shrunken centroids.
    - **pcanipals**: PCA by NIPALS algorithm.
    - **pcanipalsmiss**: PCA by NIPALS algorithm allowing missing data.
    - **plist** Print each item of a list.
    - **rowmeanskip**, **rowstdskip**, **rowsumskip**, **rowvarskip**: Row-wise operations allowing missing data.
    - **soft**: Soft thresholding.
    - **softmax**: Softmax function.
    - **spca**, **snipals**, **snipalsh**, **snipalsmix**: Sparse PCA (Shen & Hunag 2008).

- Modifications
    - Code improvement.

- Breaking changes changes
    - **covsel** has been removed and integrated into **covselr** that was
        extended and made faster. 

## *Version 0.1.23*

- New
    - **logdnorm**: Logarithm of the normal probability density estimation.
    - **rda**: Regularized discriminant analysis (RDA)

- Modifications
    - **matB**, **matW**, **lda**, **qda**: new argument 'weights'.
    - **qda**, **plsqda**, **lwplsqda**, **plsqdaavg**, **lwplsqdaavg**: new argument 'alpha' 
        (continuum from QDA toward LDA). 
    - Code improvement.

- Breaking changes changes
    - **checkdupl**, **checkmiss**: renamed to **dupl** and **miss**.
    - **fda**, **fdasvd** : argument 'pseudo' has been replaced by 'lb'
        (ridge regularization).

## *Version 0.1.22*

- New
    - **difmean** : Compute a detrimental matrix (for calibration transfer) by column 
        means difference.

- Modifications
    - Code improvement.

- Breaking changes changes
    - **calds**, **calpds**: Order of arguments 'Xt' and 'X' were inverted
        (required to be useable by **gridscore** etc.).

## *Version 0.1.21*

- New
    - **kdeda**: Discriminant analysis using non-parametric kernel Gaussian 
        density estimation (KDEDA).
    - **plskdeda**: PLS-KDEDA 

- Modifications
    - Code improvement.

- Breaking changes changes
    - **lda**, **qda**: returned output 'ds' renamed to 'dens'.

## *Version 0.1.20*

- New
    - **out**: Return if items of a vector are strictly outside of a given range.
    - **pval**: Compute p-value(s) for a distribution, an ECDF or a vector.

- Modifications
    - **plotxy**: accept a matrix (n, 2) as input.
    - Code improvement.



## *Version 0.1.19*

- New

- Modifications
    - Dependance to unused package **HypothesisTests.jl** was removed. 
    - Code cleaning.

## *Version 0.1.18*

- New
    - **confusion** Confusion matrix.
    - **plotconf** Plot confusion matrix.

- Modifications
    - **cplsravg**: new argument 'typda'. 
    - Code cleaning.

## *Version 0.1.17*

- New 
    - **lwmlrda**: k-Nearest-Neighbours locally weighted MLR-based discrimination (kNN-LWMLR-DA).
    - **lwmlrda_s**: kNN-LWMLR-DA after preliminary (linear or non-linear) dimension reduction.
    - **lwplsrda_s** kNN-LWPLSR-DA after preliminary (linear or non-linear) dimension reduction.

- Modifications
    - **lwmlr_s**: Add arguments 'psamp' and 'samp' for large nb. observations. 
    - Code cleaning.

- Breaking changes changes
    - **lwplsr_s**: Arguments and pipeline changed to be consistent 
        with **lwmlr_s**. 
    - **sampclas**: remamed to **sampcla**.

## *Version 0.1.16* 

- New
    - **dkplsrda** Discrimination by direct kernel partial least 
        squares regression (DKPLSR-DA)
    - **treer_dt** Regression tree (CART) with DecisionTree.jl
    - **rfr_dt** Random forest regression with DecisionTree.jl
    - **treeda_dt** Discrimination tree (CART) with DecisionTree.jl
    - **rfda_dt** Random forest discrimination with DecisionTree.jl

- Modifications
    - **selwold** :  add argument 'step'- 
    - Code cleaning.

- Breaking changes changes
    - **Warning**: Difficult breaking bugs appeared in C++ dll from Julia v1.8.4 
        (still present in v1.9-betas) that removed the possibility to use packages 
        LIBSVM.jl and XGBoost.jl under Windows. For this reason, Jchemo.jl stopped to use 
        these two packages. All the related functions (SVM, RF and XGBoost models) 
        were removed. For CART models (trees), they were replaced by new functions 
        using package DecisionTree.jl.  

## *Version 0.1.15* 

- New
    - **cosm** Cosinus between the columns of a matrix
    - **cosv** Cosinus between two vectors
    - **lwmlr**: k-Nearest-neighbors locally weighted multiple linear regression (kNN-LWMLR)
    - **lwmlr_s**: kNN-LWMLR after preliminary (linear or non-linear) dimension reduction
    - **pmod** Short-cut for function 'Base.parentmodule'
    - **tabdupl** Tabulate duplicated values in a vector

- Modifications
    - Improvement of **vi_baggr**
    - Code cleaning.

## *Version 0.1.14* 

- New
    - **isel**: Interval variable selection.
    - **mlev**: Return the sorted levels of a dataset.
    - **pcasph**: Spherical PCA.
    - **tabdf**: Compute the nb. occurences of groups in categorical variables of 
        a dataset.
    - **vip**: Variable importance by permutation.

- Modifications
    - **plotgrid**: add of argument 'leg'. 
    - **plotxy**: add of arguments 'circle' and 'zeros'. 
    - Code cleaning.

- Breaking changes changes
    - **aggstat** has changed (arguments).
    - **baggr_vi** renamed to **vi_baggr**
    - **baggr_oob** renamed to **oob_baggr**
    - **gridcv** and **gridcv_mb**: in output 'res_rep', colum 'rept' replaced
         by column 'repl'.
    - **iplsr** was removed and replaced by the more generic function **isel**.
    - **mtest**: Outputs 'idtrain' and 'idtest' renamed to 'train' and 'test'.
    - **rd**: argument 'corr' chanfed to 'typ'.
    - **tabn** was removed.
    - **vimp_xgb** renamed to **vi_xgb**
    - **vip**: outputs have been improved.

## *Version 0.1.13* 

- New
    - **mtest** Select indexes defining training and test sets for each column 
        of a dataframe.

- Modifications
    - Code cleaning.

## *Version 0.1.12* 
- Modifications
    - All tree functions: Internal changes to adapt to modifications in XGBoost.jl library.

## *Version 0.1.11* 
- New
    - **vip** Variable importance on PLS projections (VIP).

## *Version 0.1.10* 

- New
    - **mbwcov**: Multiblock weighted covariate analysis regression (MBWCov) (Mangana et al. 2021).

- Modifications
    - Code cleaning.

- Breaking changes changes
    - **mbmang** renamed to **mbunif** (Unified multiblock analysis).
    - **ramang** renamed to **rrr** (Reduced rank regression).

## *Version 0.1.9* 

- New
    - **rasvd**: Redundancy analysis - PCA on instrumental variables (PCAIV).
    - **ramang** Redundancy analysis regression = Reduced rank regression (RRR)
    - **mbplswest** MBPLSR - Nipals algorithm (Westerhuis et al. 1998) 

- Breaking changes changes
    - All the functions **..._avg** and **..._stack** renamed 
        to **...avg** and **...stack** (e.g., **plsr_avg** to 
        **plsravg**).
    - **caltransf_ds** and **caltransf_pds** remaned
        to **calds** and **calpds**.
    - **fnorm** renamed to **frob**.

## *Version 0.1.8* 

- New
    - **plswold**: PLSR Wold Nipals algorithm.
    - **ccawold**: CCA Wold Nipals algorithm.
    - **mbmang**: Unified multiblock data analysis of Mangana et al. 2019.

- Modifications
    - **mlrpinv_n** renamed to **mlrpinvn**
    - **pls** renamed to **plscan**.
    - **pls_svd** renamed to **plstuck**.
    - **rcca** renamed to **cca** (and argument 'alpha" to 'tau').
    - **rpmat_gauss** and **rpmat_li** renamed to **rpmatgauss** and **rpmatli** 
    - Output 'Tbl' added in **comdim** and **mbpca**.
    - Code cleaning.

## *Version 0.1.7* 

- CairoMakie.jl was removed from the dependances, and replaced by Makie.jl.
To display the plots, the user has to install and load one of
the Makie's backend (e.g., CairoMakie).

- New
    - **rcca**: Canonical correlation analysis. (RCCA).
    - **pls**: Canonical partial least squares regression (Symmetric PLS).
    - **pls_svd**: Tucker's inter-battery method of factor analysis (PLS-SVD).
    - **colnorm2** was removed, replaced by **colnorm**: 
    Norm of each column of a dataset.
    - **fnorm**: Frobenius norm of a matrix.
    - **norm2** was removed, replaced by **normw**: 
    Weighted norm of a vector.

- Modifications
    - Major changes in multiblock functions:
        - Renamed functions:
            - **mbpca_cons** ==> **mbpca**
            - **mbpca_comdim_s** ==> **comdim**
            - **mbplsr_rosa** ==> **rosaplsr**
            - **mbplsr_so** ==> **soplsr**
        - Argument 'X_bl' renamed to 'Xbl'
    - Variable 'pc' in summary outputs of PCA and KPCA functions renamed to 'lv'. 
    - Modification of all the tree functions to adapt to the new version of
    XGBoost.jl (>= 2.02) (https://juliahub.com/ui/Packages/XGBoost/rSeEh/2.0.2). 
    The new Jchemo functions does not work anymore with XGBoost.jl 1.5.2.    
    - Code cleaning.

## *Version 0.1.6*

- Package Jchemo.jl has been registered.

- Modifications
    - Code cleaning.

## *Version 0.1.5*

- Modifications
    - Code cleaning.

## *Version 0.1.4*

- New
    - **head**: Display the first rows of a dataset.

- Modifications
    - Remove of side-effects in some functions of multi-bloc analyses.

## *Version 0.1.3*

- Modifications
    - **detrend**: argument 'degree' renamed to 'pol'.
    - Code cleaning.

## *Version 0.1.2*

- Modifications
    - **detrend**: new argument 'degree'
    - **gridcvlv**: correction of a bug (typing error) inserted 
        in the last version.

## *Version 0.1.1*

- Modifications
    - **blockscal**: bug corrected in arguments.
    - Use of *multi-threading* (package Threads)
        in functions **locw** and **locwlv**, used in local models.

## *Version 0.1.0*

- Modifications
    - Argument 'scal' (X and/or Y column-scaling) added to various functions.
    - **blockscal**: names of arguments have changed.
    - **plotgrid**: argument 'indx' modified.

## *Version 0.0.26*

- New
    - **cscale**: Center and scale each column of a matrix.
    
- Modifications
    - Argument 'scal' (X and/or Y column-scaling) added to various functions.
        Work in progress. The argument will be available for all the concerned fonctions.
    - Output 'explvar' replaced by 'explvarx' in all the concerned functions.
    - **rd**: New argument 'corr'.

## *Version 0.0.25*

- New 
    - **rd**: Redundancy coefficients between two matrices.

- Modifications
    - **summary** for Plsr objects. See the example in ?plskern.

## *Version 0.0.24*

- Modifications
    - **selwold**: Argument "plot" renamed "graph" and bug fixed in plotting.

## *Version 0.0.23*

- New 
    - **occknndis**: One-class classification (OCC) using "global" k-nearest neighbors distances.
    - **occlknndis**: One-class classification (OCC) using "local" k-nearest neighbors distances.

- Modifications
    - **occsd**, **occod**, **occsdod**, **occstah**: The methods to compute the cutoff_d have changed.

## *Version 0.0.22*

- New 
    - **colmad**: Median absolute deviation (MAD) of each column of a matrix.
    - **occsdod**: One-class classification (OCC) using a consensus between PCA/PLS score (SD) and orthogonal (OD) distances.
    - **replacedict**: Replace the items of a vector by levels defined in a dictionary.
    - **stah**: Stahel-Donoho outlierness measure.

- Modifications
    - **dens**: outputs have been modified.
    - **odis** and **scordis** have been rename to **occsd** and **occod**, and modified.
    - **plotxy**: new argument "bisect".

## *Version 0.0.21* 

- New 
    - **dens**: Univariate kernel density estimation.

- Modifications 
    - All the datasets (examples) have been moved to package JchemoData
         (https://github.com/mlesnoff/JchemoData.jl)
    - **plotsp**: Argument 'nsamp' added.
    - **datasets**: removed and transferred to JchemoData.jl

## *Version 0.0.20* 

- New 
    - **covselr**: Covsel regression (Covsel+Mlr).

- Modifications 
    - **covsel**, **mlrvec**: Arguments changed.

## *Version 0.0.19* 

- New 
    - **selwold** : Wold's criterion to select dimensionality in LV (e.g., PLSR) models.
    - **plotxy** : Scatter plot (x, y) data.

- Modifications 
    - **plotscore**: Renamed to **plotgrid**.    

## *Version 0.0.18* 

- New 
    - **plotgrid** : Plot error or performance rates of model predictions.
 
- Modifications 
    - **plotsp**: argument 'size' was added.

## *Version 0.0.17* 

- New 
    - **replacebylev2** : Replace the items of an index-vector by levels.

- Modifications 
    - **aggstat** : Sorting order for dataframes.
    - **checkdupl** : bug corrected.
    - **matB**, **matW** : when requested, update of covm to cov, and aggstat output.
    - **plotsp** : faster.
    - **transfer_ds** : renamed to **caltransf_ds**.
    - **transfer_pds** : renamed to **caltransf_pds**.
    - **recodcat2num** : renamed to **recodcat2int**
    - **segmts** : A seed (MersenneTwister) can be set for the random samplings.
    - Examples added in the helps of every functions.
    - Discrimination functions: major updates.

## *Version 0.0.16*

- New 
    - **transfer_ds** : Calibration transfert with direct standardization (DS).
    - **transfer_pds** : Calibration transfert with piecewise direct standardization (PDS).

- Modifications
    - **mlr** functions : Argument 'noint' added.
    - **plsr_avg_cv** : Bug corrected.

## *Version 0.0.15*

- New 
    - **plsr_stack** : Stacking PLSR models

- Modifications
    - **aicplsr** : BIC criterion added
    - **fweight**
    - **plsr_avg** : Stacking was added
    - **plsr_avg_aic**
    - **plsr_avg_cv**
    - **lwplsr_avg**

## *Version 0.0.14*

- New 
    - **lwplsr_s** 

## *Version 0.0.13*

- New 
    - **fweight** 
    - **rowmean**, **rowstd**

- Modifications
    - **aicplsr**
    - **lwplsr_avg**
    - **plsr_avg**
    - **snv**
    - **wshenk**

## *Version 0.0.12*

- New 
    - **nco**, **nro**

- Modifications
    - **mpars** renamed to **mpar**
    - All functions terminating with "..._agg" renamed to "..._avg".

## *Version 0.0.11*

- New 
    - **blockscal_mfa**
    - **datasets**
    - **mbpca_cons**
    - **lg**
    - **ssq**

- Modifications
    - All the functions terminating with a "s" have been renamed without "s"
    (e.g., **colmeans** was renamed to **colmean**)

## *Version 0.0.10*

- New 
    - **colsum**
    - **mbpca_comdim_s**
    - **rowsum**

- Modifications
    - **nipals**
    - **mse**
    - **mbpls**

## *Version 0.0.9*

- New 
    - **blockscal_frob**, **blockscal_ncol**, **blockscal_sd**
    - **colnorm2**
    - **corm**, **covm**
    - **nipals**
    - **norm2**

- Modifications
    - **blockscal** 
    - **matcov** renamed to **covm** and extended

- Removed
    - **mbplsr_mid_avg**
    - **mbplsr_mid**
    - **mbplsr_mid_seq**

## *Version 0.0.8*

- New functions
    - **gridcv_mb**
    - **gridcvlv_mb**
    - **mbplsr_avg**
    - **mbplsr_mid**
    - **mbplsr_mid_seq**
- Modifications 
    - **rosaplsr** renamed to **mbplsr_rosa**
    - **soplsr** renamed to **mbplsr_soplsr**

## *Version 0.0.7*

- New functions
    - **mbplsr**
    - **soplsr**

## *Version 0.0.6*

- New functions
    - **colstd**
    - **plsrosa**
    - **plssimp**
    - **rosaplsr**
    - **rv**
    - **rmrows**, **rmcols**: renamed to **rmrow**, **rmcol**

- Modifications 
    - **interpl**, **interpl_mon**: changes in arguments
    - **plotsp**: changes in outputs
    - **aggstat** (::AbstractMatrix): changes in arguments and outputs
 
## *Version 0.0.5*

- New functions
    - **blockscal**
    - **pcr**
    - **rp**
    - **rpmatgauss**
    - **rpmat_li**
   
## *Version 0.0.4*

- New functions
    - **iplsr**

- Modification of **covsel**

## *Version 0.0.3*

- New functions
    - **interpl**
    - **checkdupl**, **checkmiss**

## *Version 0.0.2*

- New functions
    - **covsel**
    - **interpl** has been replaced by **interpl_mon**
- Change in output of **vi_xgb**

## *Version 0.0.1*

First version of the package
