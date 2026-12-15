"""Scoped evidence for engineering, mathematical fidelity and deployment."""

import math
from collections import defaultdict

from probllada.assets import MODEL_REVISION

REQUIRED={
    "engineering":2,"probe":2,"input_vjp":2,"fixed_count_law":2,
    "local_agreement":4,"local_fidelity":4,"discrete_fidelity":2,
    "latent_perturbation":2,"latent_gradient":2,"deployment_cost":2,
}
DEPENDENCIES={
    "native":("engineering",),"empirical":("engineering","probe"),
    "analytical":("engineering","input_vjp"),"fixed_count":("engineering","input_vjp","fixed_count_law"),
    "latent":("engineering","latent_perturbation"),"directional_latent":("engineering","latent_gradient"),
}
LIMITS={"local_relative_l2":.25,"local_absolute_l2":1e-5,"local_mean_mae":.02,
        "discrete_relative_l2":.35,"discrete_mean_mae":.25,"discrete_flip_mae":.10,
        "embedding_vjp_seconds":30.,"embedding_peak_reserved_bytes":40*1024**3}


def evidence(tables,job,path,config):
    meta={"sample_id":job["sample_id"],"job":job["key"],"evidence_path":str(path),
          "commit":config.get("commit"),"model_revision":config.get("model",MODEL_REVISION),
          "backend":config.get("backend"),"precision":config.get("precision")}
    def check(name,passed,scope="global",**extra):
        return {**meta,"gate":name,"scope":scope,"passed":bool(passed),**extra}
    for r in tables.get("controller_results",[]):
        if r.get("method")=="smoke_hard_gates":
            yield check("engineering",all(r.get(key) for key in (
                "official_equivalent","zero_equivalent","prompt_immutable","no_residual_masks","finite")))
        if r.get("probe_validated"):
            yield check("probe",r["probe_validated"],method=r["method"])
    for row in tables.get("future_belief_screen",[]):
        if row.get("candidate_count"):
            yield check("probe",row.get("target_protected",False),method=row["method"])
    if job.get("task")=="analytical_vjp":
        for row in tables.get("analytical_vjp_results",[]):
            good=row.get("anchor_consistent",False) and row["candidate_rows"]==0 and all(
                math.isfinite(x) for key in ("mean_margin","variance") for x in row[key])
            yield check("input_vjp",good,f"law:{row['method']}",method=row["method"],backend="math_sdpa")
            if row["inclusion_law"]=="uniform_without_replacement":
                yield check("fixed_count_law",good and row.get("law_draw_validated",False),
                            f"law:{row['method']}",method=row["method"])
            cost=row.get("standalone_projection_cost",{})
            setup=next(iter(tables.get("runtime_profile",[])),{})
            peak=setup.get("peak_reserved_bytes")
            if peak is not None and "vjp_wall_seconds" in cost:
                yield check("deployment_cost",cost["vjp_wall_seconds"]<=LIMITS["embedding_vjp_seconds"]
                            and peak<=LIMITS["embedding_peak_reserved_bytes"],method=row["method"])
    for row in tables.get("precision_audit",[]):
        if row["dtype"]!="torch.float32" or row["tf32"] or row.get("precision_mode","fp32")!="fp32":
            continue
        tolerance=1e-4+1e-3*row.get("jvp_vjp_scale",0.)
        agrees=row.get("jvp_vjp_allclose",row["jvp_vjp_max_abs"]<=tolerance)
        scoped=f"boundary:{row['boundary']}"
        yield check("local_agreement",agrees,scoped,scale=row["scale"],backend="math_sdpa",precision="fp32")
        if row["scale"]<=.03 and row.get("output_variation_rms",0)>0:
            err=row["vjp"]
            ok=(err["absolute_l2"]<=LIMITS["local_absolute_l2"] if err["relative_l2"] is None else
                err["relative_l2"]<=LIMITS["local_relative_l2"])
            yield check("local_fidelity",agrees and ok and row["mean_margin_mae"]<=LIMITS["local_mean_mae"],
                        scoped,scale=row["scale"],backend="math_sdpa",precision="fp32")
    for row in tables.get("scalar_distribution_results",[]):
        if row.get("reference_k",0)<32 or row["scalar_samples"]<512:
            continue
        flip_mae=max(abs(a-b) for a,b in zip(row["scalar_pairwise_flip"],row["nonlinear_pairwise_flip"],strict=True))
        joint_mae=max(abs(a-b) for a,b in zip(row["joint_scalar_restricted_flip"],row["nonlinear_restricted_flip"],strict=True))
        error=row["relative_l2"]
        ok=(row["absolute_l2"]<=LIMITS["local_absolute_l2"] if error is None else
            error<=LIMITS["discrete_relative_l2"])
        yield check("discrete_fidelity",ok and row["margin_mean_mae"]<=LIMITS["discrete_mean_mae"]
                    and max(flip_mae,joint_mae)<=LIMITS["discrete_flip_mae"],f"law:{row['method']}")
    for row in tables.get("latent_duplicate_audit",[]):
        if row.get("method") in {"isotropic","structured_directed"}:
            gate="latent_gradient" if row["method"]=="structured_directed" else "latent_perturbation"
            yield check(gate,row["distinct_perturbations"]>=2 and row["evaluated_candidates"]>=2)


def summarize(rows):
    groups=defaultdict(list)
    for row in rows:
        groups[row["gate"],row["scope"]].append(row)
    for gate in REQUIRED:
        if not any(name==gate for name,_ in groups):
            groups[gate,"global"]=[]
    scopes=[]
    for (gate,scope),items in sorted(groups.items()):
        passed=sum(r["passed"] for r in items)
        failed=len(items)-passed
        states=len({r["sample_id"] for r in items})
        scales=len({r["scale"] for r in items if "scale" in r})
        enough=states>=2 and len(items)>=REQUIRED[gate] and (not gate.startswith("local_") or scales>=2)
        scopes.append({"gate":gate,"scope":scope,"required_tests":REQUIRED[gate],"observed_tests":len(items),
                       "passed":passed,"failed":failed,"pending":max(0,REQUIRED[gate]-len(items)),
                       "states":states,"scales":scales,"supported":enough and not failed,
                       "applicable_methods":[m for m,need in DEPENDENCIES.items() if gate in need],
                       "evidence_paths":sorted({r["evidence_path"] for r in items})})
    active={row["gate"] for row in scopes if row["supported"] and row["scope"]=="global"}
    eligibility={key:{"eligible":set(required)<=active,"required":list(required),
                      "missing":sorted(set(required)-active)}
                 for key,required in DEPENDENCIES.items()}
    laws={r["scope"]:r["supported"] for r in scopes if r["gate"]=="input_vjp" and r["scope"].startswith("law:")}
    for scope,runnable in laws.items():
        law=scope.removeprefix("law:")
        gate="fixed_count" if law=="future_fixed_count" else "analytical"
        required=DEPENDENCIES[gate]
        supported=active|({"input_vjp"} if runnable else set())|{
            r["gate"] for r in scopes if r["scope"]==scope and r["gate"]=="fixed_count_law" and r["supported"]}
        missing=sorted(set(required)-supported)
        eligibility[f"{gate}:{law}"]={"eligible":not missing,"required":list(required),"missing":missing}
    flags={"engineering_passed":"engineering" in active,
           "local_fidelity_supported":[r["scope"] for r in scopes if r["gate"]=="local_fidelity" and r["supported"]],
           "discrete_fidelity_supported":[r["scope"] for r in scopes if r["gate"]=="discrete_fidelity" and r["supported"]],
           "embedding_vjp_runnable":[scope for scope,state in laws.items() if state],
           "embedding_vjp_fidelity_supported":[r["scope"] for r in scopes if r["gate"]=="discrete_fidelity" and r["supported"] and laws.get(r["scope"])],
           "deployment_cost_acceptable":"deployment_cost" in active}
    return {"checks":scopes,"eligibility":eligibility,**flags}


def controller_class(spec):
    if spec["mode"]!="risk":
        return "empirical"
    base="fixed_count" if spec["proposal"]=="future_fixed_count" else "analytical"
    return f"{base}:{spec['proposal']}"
