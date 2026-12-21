############---- Preprocessing

Base.@kwdef mutable struct ParCenter
    centrx::Symbol = :mean
end 

Base.@kwdef mutable struct ParScale
    scalx::Symbol = :std
end 

Base.@kwdef mutable struct ParCscale
    centrx::Symbol = :mean
    scalx::Symbol = :std
end 

Base.@kwdef mutable struct ParDetrendpol
    degree::Int = 1  
end 

Base.@kwdef mutable struct ParDetrendlo{Q<:Float}      
    span::Q = 0.75
    degree::Int = 2               
end 

Base.@kwdef mutable struct ParDetrendasls{Q<:Float}
    lb::Q = 10
    p::Q = 1e-3 
    tol::Q = 1e-6    # Baeck et al 2015 p.253 
    maxit::Int = 50 
    verbose::Bool = false      
end 

Base.@kwdef mutable struct ParDetrendairpls{Q<:Float}
    lb::Q = 10
    maxit::Int = 20 
    verbose::Bool = false      
end 

Base.@kwdef mutable struct ParDetrendarpls{Q<:Float}
    lb::Q = 10
    tol::Q = 1e-6    # Baeck et al 2015 p.253  
    maxit::Int = 50 
    verbose::Bool = false      
end 

Base.@kwdef mutable struct ParFdif
    npoint::Int = 3  
end 

Base.@kwdef mutable struct ParInterpl{Q<:Float}
    wl::Union{AbstractVector{Q}, UnitRange{Q}, StepRangeLen{Q}} = range(1, 10; length = 3)
    wlfin::Union{AbstractVector{Q}, UnitRange{Q}, StepRangeLen{Q}} = range(1, 10; length = 3)
end 

Base.@kwdef mutable struct ParMavg
    npoint::Int = 5  
end 

Base.@kwdef mutable struct ParEmsc
    degree::Int = 1 
end 

Base.@kwdef mutable struct ParSavgol
    npoint::Int = 11  
    deriv::Int = 1     
    degree::Int = 2  
end 

Base.@kwdef mutable struct ParSnv
    centrx::Symbol = :mean
    scalx::Symbol = :std  
end 

Base.@kwdef mutable struct ParRmgap
    indexcol::Union{Int, AbstractVector{Int}} = 10 
    npoint::Int = 5  
end 

############---- Dimension reduction

Base.@kwdef mutable struct ParNipals{Q<:Float}
    tol::Q = 1e-8 
    maxit::Int = 200                    
end 

Base.@kwdef mutable struct ParSnipals{Q<:Float}
    meth::Symbol = :soft
    nvar::Union{Int, AbstractVector{Int}} = 1    
    tol::Q = 1e-8 
    maxit::Int = 200                    
end 

Base.@kwdef mutable struct ParPca
    nlv::Int = 1   
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParPcanipals{Q<:Float}
    nlv::Int = 1     
    gs::Bool = true   
    tol::Q = 1e-8   
    maxit::Int = 200     
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParPcapp
    nlv::Int = 1
    nsim::Int = 2000  
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParPcaout{Q<:Float}
    nlv::Int = 1
    prm::Q = .3  
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParSpca{Q<:Float}
    nlv::Int = 1 
    meth::Symbol = :soft 
    algo::Symbol = :shen  # masked in the API
    defl::Symbol = :v
    nvar::Union{Int, AbstractVector{Int}} = 1  
    tol::Q = 1e-8 
    maxit::Int = 200   
    scalx::Symbol = :none                   
end 

Base.@kwdef mutable struct ParKern{Q<:Float}  
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1                        
end 

Base.@kwdef mutable struct ParKpca{Q<:Float}
    nlv::Int = 1 
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1        
    scalx::Symbol = :none                   
end 

Base.@kwdef mutable struct ParRp{Q<:Float}
    nlv::Int = 1    
    meth::Symbol = :gauss  
    s::Q = 1. 
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParUmap{Q<:Float}
    psamprow::Q = 1.     
    nlv::Int = 1
    metric = Distances.Euclidean()
    n_neighbors::Int = 15 
    min_dist::Q = .1                 
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParCovsel
    nlv::Int = 1    
    scalx::Symbol = :none  
    scaly::Symbol = :none
end 

Base.@kwdef mutable struct ParFda{Q<:Float}
    nlv::Int = 1     
    lb::Q = 1e-6 
    prior::Union{Symbol, AbstractVector{Q}} = :prop                  
    scalx::Symbol = :none 
end 

# Multiblock

Base.@kwdef mutable struct ParBlock
    centrx::Union{Symbol, Vector{Symbol}} = :none  
    scalx::Union{Symbol, Vector{Symbol}} = :none  
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParCca{Q<:Float}
    nlv::Int = 1     
    tau::Q = 1e-8
    tol::Q = 1e-8   
    maxit::Int = 200    
    scalx::Symbol = :none  
    scaly::Symbol = :none 
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParCcawold{Q<:Float}
    nlv::Int = 1     
    tau::Q = 1e-8
    tol::Q = 1e-8   
    maxit::Int = 200    
    scalx::Symbol = :none  
    scaly::Symbol = :none 
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParPls2bl    # plscan, plstuck
    nlv::Int = 1     
    scalx::Symbol = :none  
    scaly::Symbol = :none 
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParRasvd{Q<:Float}
    nlv::Int = 1     
    tau::Q = 1e-8
    scalx::Symbol = :none  
    scaly::Symbol = :none 
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParCpca{Q<:Float}   # cpca, comdim
    nlv::Int = 1     
    tol::Q = 1e-8   
    maxit::Int = 200    
    scalx::Union{Symbol, Vector{Symbol}} = :none
    bscal::Symbol = :none   
end 

############---- Regression

Base.@kwdef mutable struct ParMlr
    noint::Bool = false                      
end 

Base.@kwdef mutable struct ParPlsr    # all except plswold
    nlv::Int = 1                    
    scalx::Symbol = :none  
    scaly::Symbol = :none 
end 

Base.@kwdef mutable struct ParPlswold{Q<:Float}    
    nlv::Int = 1     
    tol::Q = 1e-8
    maxit::Int = 200  
    scalx::Symbol = :none  
    scaly::Symbol = :none 
end 

Base.@kwdef mutable struct ParCglsr
    nlv::Int = 1 
    gs::Bool = true       
    filt::Bool = true              
    scalx::Symbol = :none  
end  

Base.@kwdef mutable struct ParPcr
    nlv::Int = 1    
    scalx::Symbol = :none                   
end

Base.@kwdef mutable struct ParRrr{Q<:Float}
    nlv::Int = 1 
    tau::Q = 1e-8       
    tol::Q = 1e-8  
    maxit::Int = 200     
    scalx::Symbol = :none  
    scaly::Symbol = :none                   
end 

Base.@kwdef mutable struct ParPlsravg
    algo::Symbol = :unif                   
    nlv::AbstractVector{Int} = 1:1                    
    scalx::Symbol = :none  
    scaly::Symbol = :none 
end 

Base.@kwdef mutable struct ParPlsravgunif
    nlv::AbstractVector{Int} = 1:1                    
    scalx::Symbol = :none  
    scaly::Symbol = :none 
end 

Base.@kwdef mutable struct ParSplsr{Q<:Float}
    nlv::Int = 1 
    meth::Symbol = :soft
    nvar::Union{Int, AbstractVector{Int}} = 1
    tol::Q = 1e-8 # used when Y (n, q) (snipals)
    maxit::Int = 200              # used when Y (n, q) (snipals)
    scalx::Symbol = :none  
    scaly::Symbol = :none                   
end 

Base.@kwdef mutable struct ParSpcr{Q}
    nlv::Int = 1 
    meth::Symbol = :soft 
    algo::Symbol = :shen  # masked in the API
    defl::Symbol = :v
    nvar::Union{Int, AbstractVector{Int}} = 1  
    tol::Q = 1e-8 
    maxit::Int = 200   
    scalx::Symbol = :none  
end 

Base.@kwdef mutable struct ParMwplsr
    npoint::Int = 21
    K::Int = 3      
    rep::Int = 10   
    h::Float = 1. 
    score::Function = rmsep                    
    nlv::Int = 15
    scalx::Union{Symbol, Vector{Symbol}} = :none
    scaly::Symbol = :none
end 

Base.@kwdef mutable struct ParPlsrout{Q<:Float}
    nlv::Int = 1 
    prm::Q = .3         
    scalx::Symbol = :none  
    scaly::Symbol = :none 
end 

Base.@kwdef mutable struct ParKplsr{Q<:Float} 
    nlv::Int = 1 
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1 
    tol::Q = 1e-8   
    maxit::Int = 200            
    scalx::Symbol = :none  
    scaly::Symbol = :none                   
end 

# Multiblock

Base.@kwdef mutable struct ParMbplsr{Q<:Float}    # mbplsr, mbplswest
    nlv::Int = 1 
    tol::Q = 1e-8                  # mbplswest
    maxit::Int = 200               # mbplswest     
    scalx::Union{Symbol, Vector{Symbol}} = :none
    scaly::Symbol = :none  
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParRosaplsr
    nlv::Int = 1     
    scalx::Union{Symbol, Vector{Symbol}} = :none
    scaly::Symbol = :none  
end 

Base.@kwdef mutable struct ParSoplsr
    nlv::Union{Int, AbstractVector{Int}} = 1     
    scalx::Union{Symbol, Vector{Symbol}} = :none
    scaly::Symbol = :none    
end 

# End

Base.@kwdef mutable struct ParRr{Q<:Float}   
    lb::Q = 1e-6                    
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParKrr{Q<:Float} 
    lb::Q = 1e-6
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1                       
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParLoessr{Q<:Float}      
    span::Q = 0.75
    degree::Int = 2               
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParKnn{Q<:Float}    # knnr, knnda                
    metric::Symbol = :eucl                  
    h::Q = Inf                        
    k::Int = 1                              
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                               
    scalx::Symbol = :none                   
end 

Base.@kwdef mutable struct ParLwmlr{Q<:Float}    # lwmlr, lwmlrda                
    metric::Symbol = :eucl                  
    h::Q = Inf                        
    k::Int = 30                              
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                               
    scalx::Symbol = :none 
    store::Bool = false                
end 

Base.@kwdef mutable struct ParLwplsr{Q<:Float}  
    nlvdis::Int = 0                         
    metric::Symbol = :eucl                  
    k::Int = 30                              
    h::Q = Inf                        
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    nlv::Int =  1   
    scalx::Symbol = :none  
    scaly::Symbol = :none
    store::Bool = false                    
end 

Base.@kwdef mutable struct ParLwplsravg{Q<:Float}
    nlvdis::Int = 0                         
    metric::Symbol = :eucl                  
    k::Int = 30                              
    h::Q = Inf                        
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    nlv::AbstractVector{Int} = 1:1     
    scalx::Symbol = :none  
    scaly::Symbol = :none
    store::Bool = false                  
end 

Base.@kwdef mutable struct ParProtoplsr{Q<:Float}
    nlvdis::Int = 0                         
    metric::Symbol = :eucl  
    nproto::Int = 2
    typsamp::Symbol = :rand
    k::Int = 30 
    centroid::Bool = false
    nlv::Int = 1  
    K::Int = 5    
    kavg::Int = 1                              
    h::Q = Inf                        
    criw::Q = 4                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    scalx::Symbol = :none  
    scaly::Symbol = :none
    seed::Union{Nothing, Int} = nothing     
end

Base.@kwdef mutable struct ParClustplsr{Q<:Float} 
    nlvdis::Int = 0                             
    metric::Symbol = :eucl  
    nproto::Int = 2
    nlv::Int = 1
    K::Int = 5   
    kavg::Int = 1                              
    h::Q = Inf                        
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    scalx::Symbol = :none  
    scaly::Symbol = :none
    seed::Union{Nothing, Int} = nothing
end

# Svm, Trees

Base.@kwdef mutable struct ParSvm{Q<:Float64}    # svmr, svmda   # !!!: LIBSVM requires Float64
    kern::Symbol = :rbf    
    gamma::Q = 1.  
    coef0::Q = 0.   
    degree::Int = 1    
    cost::Q = 1.  
    epsilon::Q = .1 
    scalx::Symbol = :none         
end 

Base.@kwdef mutable struct ParTree{Q<:Float}    # treer, treeda
    n_subfeatures::Q = 0.  
    max_depth::Int = -1   
    min_samples_leaf::Int = 5       
    min_samples_split::Int = 5
    scalx::Symbol = :none              
    rng = Random.GLOBAL_RNG
end 

Base.@kwdef mutable struct ParRf{Q<:Float}    # rfr, rfda
    n_trees::Int = 100   
    partial_sampling::Q = .7  
    n_subfeatures::Q = -1.   
    max_depth::Int = -1    
    min_samples_leaf::Int = 5  
    min_samples_split::Int = 5    
    mth::Bool = true  
    scalx::Symbol = :none         
    rng = Random.GLOBAL_RNG
end 

############---- Discrimination

Base.@kwdef mutable struct ParMlrda{Q<:Float}
    prior::Union{Symbol, AbstractVector{Q}} = :prop                   
end 

Base.@kwdef mutable struct ParRrda{Q<:Float}
    lb::Q = 1e-6
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    scalx::Symbol = :none                    
end 

Base.@kwdef mutable struct ParKrrda{Q<:Float}
    lb::Q = 1e-6
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1      
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    scalx::Symbol = :none                    
end 

#

Base.@kwdef mutable struct ParLogdnorm
    simpl::Bool = false 
end 

Base.@kwdef mutable struct ParLogdkern{Q<:Float}
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1. 
end 

Base.@kwdef mutable struct ParDmnorm
    simpl::Bool = false 
end 

Base.@kwdef mutable struct ParDmkern{Q<:Float}
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1. 
end 

Base.@kwdef mutable struct ParLda{Q<:Float}
    prior::Union{Symbol, AbstractVector{Q}} = :prop                     
end 

Base.@kwdef mutable struct ParQda{Q<:Float}
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    alpha::Q = 0.                      
end 

Base.@kwdef mutable struct ParKdeda{Q<:Float}
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1. 
end 

Base.@kwdef mutable struct ParRda{Q<:Float}
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    alpha::Q = 0.
    lb::Q = 1e-6
    simpl::Bool = false 
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParPlsda{Q<:Float}    # plsrda, plslda
    nlv::Int = 1
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    scalx::Symbol = :none                    
end 

Base.@kwdef mutable struct ParPlsqda{Q<:Float}
    nlv::Int = 1
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    alpha::Q = 0. 
    scalx::Symbol = :none                 
end 

Base.@kwdef mutable struct ParPlskdeda{Q<:Float}
    nlv::Int = 1
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1. 
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParSplsda{Q<:Float}    # splsrda, splslda
    nlv::Int = 1
    meth::Symbol = :soft 
    nvar::Union{Int, AbstractVector{Int}} = 1  
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    tol::Q = 1e-8 
    maxit::Int = 200   
    scalx::Symbol = :none                    
end 

Base.@kwdef mutable struct ParSplsqda{Q<:Float}
    nlv::Int = 1
    meth::Symbol = :soft 
    nvar::Union{Int, AbstractVector{Int}} = 1  
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    alpha::Q = 0.   
    tol::Q = 1e-8 
    maxit::Int = 200    
    scalx::Symbol = :none                    
end 

Base.@kwdef mutable struct ParSplskdeda{Q<:Float}
    nlv::Int = 1
    meth::Symbol = :soft 
    nvar::Union{Int, AbstractVector{Int}} = 1  
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1. 
    tol::Q = 1e-8 
    maxit::Int = 200   
    scalx::Symbol = :none 
end 

Base.@kwdef mutable struct ParMwplsqda{Q<:Float}
    npoint::Int = 21
    K::Int = 3      
    rep::Int = 3   
    h::Float = 1. 
    score::Function = errp                    
    nlv::Int = 15
    prior::Union{Symbol, Vector{Symbol}} = :prop
    alpha::Union{Q, AbstractVector{Q}} = 0. 
    scalx::Union{Symbol, Vector{Symbol}} = :none
end 

Base.@kwdef mutable struct ParKplsda{Q<:Float}    # kplsrda, kplslda
    nlv::Int = 1
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1      
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    scalx::Symbol = :none                    
end 

Base.@kwdef mutable struct ParKplsqda{Q<:Float}
    nlv::Int = 1
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1 
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    alpha::Q = 0.    
    scalx::Symbol = :none                    
end 

Base.@kwdef mutable struct ParKplskdeda{Q<:Float}
    nlv::Int = 1
    kern::Symbol = :rbf     
    gamma::Q = 1.  
    coef0::Q = 0.
    degree::Int = 1 
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1. 
    scalx::Symbol = :none 
end 

#

Base.@kwdef mutable struct ParMbplsda{Q<:Float}  # mbplsrda, mbplslda
    nlv::Int = 1
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    scalx::Union{Symbol, Vector{Symbol}} = :none                    
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParMbplsqda{Q<:Float}  
    nlv::Int = 1
    prior::Union{Symbol, AbstractVector{Q}} = :prop 
    alpha::Q = 0.   
    scalx::Union{Symbol, Vector{Symbol}} = :none                    
    bscal::Symbol = :none   
end 

Base.@kwdef mutable struct ParMbplskdeda{Q<:Float}  
    nlv::Int = 1
    prior::Union{Symbol, AbstractVector{Q}} = :prop 
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1.  
    scalx::Union{Symbol, Vector{Symbol}} = :none                   
    bscal::Symbol = :none   
end 

# 

Base.@kwdef mutable struct ParSoplsda{Q<:Float}  # soplsrda, soplslda
    nlv::Union{Int, AbstractVector{Int}} = 1     
    prior::Union{Symbol, AbstractVector{Q}} = :prop   
    scalx::Union{Symbol, Vector{Symbol}} = :none                     
end 

Base.@kwdef mutable struct ParSoplsqda{Q<:Float}  
    nlv::Union{Int, AbstractVector{Int}} = 1       
    prior::Union{Symbol, AbstractVector{Q}} = :prop 
    alpha::Q = 0.   
    scalx::Union{Symbol, Vector{Symbol}} = :none                  
end 

Base.@kwdef mutable struct ParSoplskdeda{Q<:Float}  
    nlv::Union{Int, AbstractVector{Int}} = 1     
    prior::Union{Symbol, AbstractVector{Q}} = :prop 
    h::Union{Nothing, Q, AbstractVector{Q}} = nothing  
    a::Q = 1.  
    scalx::Union{Symbol, Vector{Symbol}} = :none                     
end 

# 

Base.@kwdef mutable struct ParLwplsda{Q<:Float}    # lwplsrda, lwplslda 
    nlvdis::Int = 0                         
    metric::Symbol = :eucl                  
    h::Q = Inf                        
    k::Int = 30                              
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    nlv::Int = 1      
    scalx::Symbol = :none 
    store::Bool = false                    
end 

Base.@kwdef mutable struct ParLwplsqda{Q<:Float}    
    nlvdis::Int = 0                         
    metric::Symbol = :eucl                  
    h::Q = Inf                        
    k::Int = 30                              
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    prior::Union{Symbol, AbstractVector{Q}} = :prop
    nlv::Int = 1 
    alpha::Q = 0.        
    scalx::Symbol = :none 
    store::Bool = false                  
end 

Base.@kwdef mutable struct ParProtoplsqda{Q<:Float}
    nlvdis::Int = 0                             
    metric::Symbol = :eucl  
    nproto::Int = 2
    typsamp::Symbol = :rand
    k::Int = 30 
    centroid::Bool = false
    nlv::Int = 1
    alpha::Q = .0
    K::Int = 5   
    kavg::Int = 1                              
    h::Q = Inf                        
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    scalx::Symbol = :none  
    seed::Union{Nothing, Int} = nothing
end

Base.@kwdef mutable struct ParClustplsqda{Q<:Float} 
    nlvdis::Int = 0                             
    metric::Symbol = :eucl  
    nproto::Int = 2
    nlv::Int = 1
    alpha::Q = .0
    K::Int = 5   
    kavg::Int = 1                              
    h::Q = Inf                        
    criw::Q = 4.                       
    squared::Bool = false                   
    tolw::Q = 1e-4                    
    scalx::Symbol = :none  
    seed::Union{Nothing, Int} = nothing
end

############---- Occ

Base.@kwdef mutable struct ParOccstah{Q<:Float} 
    nlv::Int = 500
    typcut::Symbol = :mad   
    cri::Q = 3.
    alpha::Q = .025 
    scalx::Symbol = :none 
    seed::Union{Nothing, Int} = nothing                   
end 

Base.@kwdef mutable struct ParOcc{Q<:Float}    # occsd, occod
    nlv::Union{Nothing, Int} = nothing
    typcut::Symbol = :mad   
    cri::Q = 3.
    alpha::Q = .025 
end 

Base.@kwdef mutable struct ParOccsdod{Q<:Float}
    nlv::Union{Nothing, Int} = nothing
    typcut::Symbol = :mad   
    cri::Q = 3.
    alpha::Q = .025 
    gamma::Q = .5
    fscal::Function = madv
end 

Base.@kwdef mutable struct ParOccdds{Q<:Float}
    nlv::Union{Nothing, Int} = nothing
    fcentr::Function = meanv
    fscal::Function = stdv
    alpha::Q = .05 
end 

Base.@kwdef mutable struct ParOccknn{Q<:Float}
    nsamp::Int = 100
    metric::Symbol = :eucl                                       
    k::Int = 1     
    algo::Function = sum
    typcut::Symbol = :mad   
    cri::Q = 3.
    alpha::Q = .025 
    scalx::Symbol = :none 
    seed::Union{Nothing, Int} = nothing                  
end 

Base.@kwdef mutable struct ParOccmwpca{Q<:Float}
    npoint::Int = 21   
    fun::Function = pcasvd
    nlv::Int = 5
    pctvar::Q = .95
    typcut::Symbol = :mad   
    cri::Q = 3.
    alpha::Q = .025 
    gamma::Q = .5
    scalx::Symbol = :none
end 

Base.@kwdef mutable struct ParOccmwpls{Q<:Float}
    npoint::Int = 21   
    nlv::Int = 5
    K::Int = 5
    rep::Int = 10
    typcut::Symbol = :mad   
    cri::Q = 3.
    alpha::Q = .025 
    gamma::Q = .5
    scalx::Symbol = :none
    scaly::Symbol = :none
end 


