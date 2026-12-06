module Drill_EnzymeExt

using Drill.Models: _FusedQActivations, _q_parallel_fused!
using Enzyme: Enzyme, Active, Annotation, Const, Duplicated, EnzymeRules
using LinearAlgebra: mul!
using Lux: AutoEnzyme, relu, tanh_fast
import Drill: make_gradient_buffer, value_and_gradient, value_and_gradient!,
    zero_gradient_buffer!

# Enzyme differentiates a scalar function; the auxiliary output leaves through a Ref,
# written by a setter Enzyme treats as inactive.
_set_aux!(aux_ref, aux) = (aux_ref[] = aux; nothing)
EnzymeRules.inactive(::typeof(_set_aux!), ::Any...) = nothing

function _loss_only(f::F, x, aux_ref, args...) where {F}
    loss, aux = f(x, args...)
    _set_aux!(aux_ref, aux)
    return loss
end

# A Ref for `f(x, args...)[2]`: typed when inference gives a concrete type, else `Ref{Any}`
function _aux_ref(f::F, x, args...) where {F}
    R = Core.Compiler.return_type(f, Tuple{typeof(x), map(typeof, args)...})
    if R <: Tuple{Any, Any} && isconcretetype(fieldtype(R, 2))
        return Ref{fieldtype(R, 2)}()
    end
    return Ref{Any}(nothing)
end

function _primal_mode(ad::AutoEnzyme)
    mode = Enzyme.ReverseWithPrimal
    if ad.mode !== nothing && Enzyme.runtime_activity(ad.mode)
        mode = Enzyme.set_runtime_activity(mode)
    end
    return mode
end

make_gradient_buffer(::AutoEnzyme, x) = Enzyme.make_zero(x)

function value_and_gradient!(dx, ad::AutoEnzyme, f::F, x, args...) where {F}
    zero_gradient_buffer!(dx)
    aux_ref = _aux_ref(f, x, args...)
    _, loss = Enzyme.autodiff(
        _primal_mode(ad), Const(_loss_only), Active,
        Const(f), Duplicated(x, dx), Const(aux_ref), map(Const, args)...,
    )
    return loss, aux_ref[], dx
end

value_and_gradient!(::Nothing, ad::AutoEnzyme, f::F, x, args...) where {F} = value_and_gradient(ad, f, x, args...)

function value_and_gradient(ad::AutoEnzyme, f::F, x, args...) where {F}
    dx = Enzyme.make_zero(x)
    return value_and_gradient!(dx, ad, f, x, args...)
end

function _q_preact_grad!(dy::Matrix{T}, y::Matrix{T}, ::typeof(identity)) where {T}
    return dy
end

function _q_preact_grad!(dy::Matrix{T}, y::Matrix{T}, ::typeof(relu)) where {T}
    @assert axes(dy) == axes(y)
    z = zero(T)
    @inbounds @simd for i in eachindex(dy, y)
        dy[i] = y[i] > z ? dy[i] : z
    end
    return dy
end

function _q_preact_grad!(dy::Matrix{T}, y::Matrix{T}, ::Union{typeof(tanh), typeof(tanh_fast)}) where {T}
    @assert axes(dy) == axes(y)
    @inbounds @simd for i in eachindex(dy, y)
        yi = y[i]
        dy[i] *= one(T) - yi * yi
    end
    return dy
end

function _accum_col_sum!(db::Vector{T}, dy::Matrix{T}) where {T}
    m, n = size(dy)
    @assert length(db) == m
    @inbounds for j in 1:n
        @simd for i in 1:m
            db[i] += dy[i, j]
        end
    end
    return db
end

function EnzymeRules.augmented_primal(
        cfg::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(_q_parallel_fused!)},
        ::Type{Const{Nothing}},
        y::Annotation{Matrix{T}},
        act::Const{<:_FusedQActivations},
        W_f::Annotation{Matrix{T}},
        b_f::Annotation{Vector{T}},
        W_a::Annotation{Matrix{T}},
        b_a::Annotation{Vector{T}},
        feats::Annotation{<:AbstractMatrix{T}},
        actions::Annotation{<:AbstractMatrix{T}},
    ) where {T <: AbstractFloat}
    ov = EnzymeRules.overwritten(cfg)
    active_y = !(y isa Const)
    W_f_cache = active_y && !(feats isa Const) && ov[4] ? copy(W_f.val) : nothing
    W_a_cache = active_y && !(actions isa Const) && ov[6] ? copy(W_a.val) : nothing
    feats_cache = active_y && !(W_f isa Const) && ov[8] ? copy(feats.val) : nothing
    actions_cache = active_y && !(W_a isa Const) && ov[9] ? copy(actions.val) : nothing
    _q_parallel_fused!(y.val, act.val, W_f.val, b_f.val, W_a.val, b_a.val, feats.val, actions.val)
    return EnzymeRules.AugmentedReturn(nothing, nothing, (W_f_cache, W_a_cache, feats_cache, actions_cache))
end

function EnzymeRules.reverse(
        cfg::EnzymeRules.RevConfigWidth{1},
        ::Const{typeof(_q_parallel_fused!)},
        ::Type{Const{Nothing}},
        tape,
        y::Annotation{Matrix{T}},
        act::Const{<:_FusedQActivations},
        W_f::Annotation{Matrix{T}},
        b_f::Annotation{Vector{T}},
        W_a::Annotation{Matrix{T}},
        b_a::Annotation{Vector{T}},
        feats::Annotation{<:AbstractMatrix{T}},
        actions::Annotation{<:AbstractMatrix{T}},
    ) where {T <: AbstractFloat}
    W_f_cache, W_a_cache, feats_cache, actions_cache = tape
    if !(y isa Const) && y.dval !== y.val
        ov = EnzymeRules.overwritten(cfg)
        W_f_val = ov[4] && W_f_cache !== nothing ? W_f_cache : W_f.val
        W_a_val = ov[6] && W_a_cache !== nothing ? W_a_cache : W_a.val
        feats_val = ov[8] && feats_cache !== nothing ? feats_cache : feats.val
        actions_val = ov[9] && actions_cache !== nothing ? actions_cache : actions.val

        dy = _q_preact_grad!(y.dval, y.val, act.val)
        !(b_f isa Const) && b_f.dval !== b_f.val && _accum_col_sum!(b_f.dval, dy)
        !(b_a isa Const) && b_a.dval !== b_a.val && _accum_col_sum!(b_a.dval, dy)
        !(W_f isa Const) && W_f.dval !== W_f.val && mul!(W_f.dval, dy, feats_val', one(T), one(T))
        !(W_a isa Const) && W_a.dval !== W_a.val && mul!(W_a.dval, dy, actions_val', one(T), one(T))
        !(feats isa Const) && feats.dval !== feats.val && mul!(feats.dval, W_f_val', dy, one(T), one(T))
        !(actions isa Const) && actions.dval !== actions.val && mul!(actions.dval, W_a_val', dy, one(T), one(T))
        fill!(y.dval, zero(T))
    end
    return ntuple(Returns(nothing), 8)
end

end
