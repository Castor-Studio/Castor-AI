# Parité IA Python (`Castor-AI`) ↔ IA C# (`Castor-AI-Worker`) — Module Paintball

Ce document fait le lien entre l'implémentation Python de référence (`packages/paintball`) et le contrat gRPC v1 de `Castor-AI-Worker` (`Castor.AI.Contracts/Protos/castor_ai.proto`) afin de préparer le portage / la communication avec le Backend.

---

## 1. Capacités du Worker (`WorkerCapabilities`)

| Champ Proto (`castor.ai.v1`) | Valeur Paintball |
| :--- | :--- |
| `domain` | `"paintball"` |
| `required_inputs` | `[INPUT_KIND_VIDEO]` |
| `optional_inputs` | `[INPUT_KIND_PAYLOAD]` (ex: reset de round manuel / override arbitre) |
| `transports` | `[TRANSPORT_KIND_SHARED_MEMORY]` (local) / `[TRANSPORT_KIND_ENCODED_STREAM]` (cloud) |
| `max_cameras` | `3` (`wide`, `team_a`, `team_b`) + layout virtuel `split_breakout` |
| `preferred_video` | `1280x720`, `RGB24` / `BGRA8`, `30 fps` |

---

## 2. Descripteurs de Caméras (`CameraDescriptor`)

| `role` (Proto) | `CameraRole` (Python) | Rôle métier Xball 5v5 |
| :--- | :--- | :--- |
| `"wide"` | `CameraRole.WIDE` | Plan large fixe en hauteur (source principale pour le tracking terrain & zones) |
| `"team_a"` | `CameraRole.TEAM_A` | Caméra côté Équipe A (utilisée au Split-Screen Breakout + gros plans Snake/Bunker) |
| `"team_b"` | `CameraRole.TEAM_B` | Caméra côté Équipe B (utilisée au Split-Screen Breakout + gros plans Snake/Bunker) |
| `"split_breakout"` *(scene_id)* | `CameraRole.SPLIT_BREAKOUT` | Vue scindée 50/50 des deux équipes durant les 5 premières secondes (Breakout) |

---

## 3. Métriques & Flags (`WorkerStats` ↔ `PaintballTelemetry.to_worker_metrics()`)

### Métriques Session (`SCOPE_SESSION`)
| Clé `WorkerStats.metrics[key]` | Unité | Plage | Description |
| :--- | :--- | :---: | :--- |
| `round_elapsed_s` | `s` | `0..300` | Temps écoulé depuis le début du point |
| `team_a_alive` | `players` | `0..5` | Joueurs actifs restants Équipe A |
| `team_b_alive` | `players` | `0..5` | Joueurs actifs restants Équipe B |
| `referees_detected` | `refs` | `0..10` | Arbitres filtrés sur la frame |
| `snake_intensity` | `ratio` | `0..1` | Intensité d'action dans le couloir Snake (priorité #1) |
| `bunker_intensity` | `ratio` | `0..1` | Intensité d'action aux bunkers centraux (priorité #2) |
| `is_breakout` | `bool` | `0..1` | `1.0` pendant les 5 premières secondes (Split-Screen) |
| `round_over` | `bool` | `0..1` | `1.0` si buzzer ou élimination complète (`0` joueur) |

### Flags Caméra (`FlagDescriptor` / `CameraStats.flags`)
- `breakout_active` : Phase Breakout en cours (`0..5s`).
- `snake_action` : Duel ou progression active dans le Snake (`snake_intensity >= 0.5`).
- `bunker_action` : Duel actif au bunker central (`bunker_intensity >= 0.4`).
- `buzzer_pressed` : Un joueur actif a atteint la base adverse après le breakout.

---

## 4. Profil Dashboard C# prêt à l'emploi (`profiles/paintball.json`)

Pour tester dans `Castor.AI.Dashboard` une fois le worker Paintball C# branché :
```json
{
  "name": "Paintball Xball 5v5 - Fixed Wide",
  "domain": "paintball",
  "params": {
    "detector_mode": "fixed",
    "breakout_duration_s": "5.0",
    "min_hold_s": "2.5",
    "bleachers_max_y": "0.095"
  },
  "arbiter": {
    "min_confidence": 0.5,
    "max_decision_age_ms": 500,
    "manual_lock_ms": 5000,
    "default_min_hold_ms": 2500
  },
  "initial_camera": "cam-wide",
  "cameras": [
    { "id": "cam-wide", "label": "Wide", "role": "wide" },
    { "id": "cam-team-a", "label": "Team A", "role": "team_a" },
    { "id": "cam-team-b", "label": "Team B", "role": "team_b" }
  ]
}
```
