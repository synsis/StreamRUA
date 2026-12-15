# StreamRUA Streaming Robot DSL Specification (v0.1)

## Design Principles
1. **One command per line (`\n`-delimited):** Executable the moment `\n` arrives during SSE streaming. Zero JSON braces, zero markdown fences, zero prose.
2. **Versioned Scene References (`o<id>:<inc>`):** Avoids fragile raw pixel/3D guessing when an object is in the scene table; supports explicit coordinate fallback (`xyz`) only when needed.
3. **Closed, Typed Motion Profiles:** No generated Python, no arbitrary loops, no invented safety parameters.
4. **Epoch & Snapshot Binding:** Every turn binds to `(epoch, snapshot_id)`. Lines emitted after `done` or from a cancelled epoch are discarded immediately.

## Grammar (EBNF)

```ebnf
line         = command LF ;
ref          = "o" UINT ":" UINT ;           (* persistent object ID : incarnation *)
affordance   = "pregrasp" | "grasp" | "preplace" | "support" | "handle" ;
profile      = "slow" | "normal" ;
grip_profile = "gentle" | "firm" ;
num          = ["-"] DIGIT+ ["." DIGIT+] ;

command      = "reach" SP ref SP affordance SP profile
             | "move" SP num SP num SP num SP profile          (* fallback world xyz in meters *)
             | "delta" SP num SP num SP num SP profile         (* relative EEF delta dx dy dz *)
             | "close" [SP ref] [SP grip_profile]
             | "open" [SP ref]                                 (* requires verified support or release clearance *)
             | "lift" SP num [SP profile]                      (* vertical +z lift in meters, [0.02, 0.30] *)
             | "yaw" SP num [SP profile]                       (* EEF yaw rotation in degrees *)
             | "inspect" SP ref                                (* zoom/re-segment target region next turn *)
             | "observe"                                       (* explicit turn end to refresh scene *)
             | "done" [SP QUOTED_TEXT] ;
```

## Example Streamed Turn

```text
reach o1:1 pregrasp normal
reach o1:1 grasp slow
close o1:1 gentle
lift 0.12 slow
reach o2:1 preplace normal
reach o2:1 support slow
open o2:1
lift 0.10 normal
done "placed black bowl on plate"
```

## Evidence Contract Per Command

| Command | Required Preconditions at Dispatch | Expected Receipt Effect | Re-Bind Policy |
|---|---|---|---|
| `reach oK:I pregrasp` | `oK:I` tracked, age `<= max_age`, reachable | EEF moves above `oK:I` | JIT re-bind if drift `<= 6 cm`; else epoch replan |
| `reach oK:I grasp` | `oK:I` tracked, gripper open | EEF descends to grasp pose | JIT re-bind if drift `<= 3 cm`; else epoch replan |
| `close oK:I` | EEF near `oK:I` grasp envelope | Gripper closes; sets `held_object = oK:I` if width/contact verified; else `empty_grasp` fault | No re-bind; immediate proprio verify |
| `lift dz` | Reachable `z + dz <= z_max` | EEF lifts; continuous slip monitor if `held_object != None` | Uses live EEF pose |
| `reach oM:J preplace/support` | `oM:J` tracked; if `held_object != None`, slip monitor active | EEF moves to placement pose | JIT re-bind if drift `<= 5 cm`; else epoch replan |
| `open [oM:J]` | **Irreversible Gate:** if `held_object != None`, verify support proximity (`oM:J` or table) unless explicitly overridden | Releases gripper; clears `held_object` | If denied by Safety Gate, **hold grasp** & request replan |
| `done "..."` | Enters post-`done` `step_done` verification (or benchmark verifier) | Ends episode if verified; else appends feedback & continues | Never trusts bare `done` without evidence check |
