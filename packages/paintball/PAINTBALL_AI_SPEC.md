# 🎯 CastoStudio — Module IA Paintball (Speedball / Xball)
## Spécification Complète : PRD, TRD, UI/UX, Architecture & Plan d'Implémentation (TDD, DDT, SDD)

---

## 1. 📋 PRD (Product Requirements Document)

### 1.1 Contexte & Vision
Le Paintball sportif moderne (**Speedball / Xball / NXL**) est l'un des sports les plus rapides et intenses au monde. Deux équipes de 5 joueurs s'affrontent sur un terrain miroir de 36 m × 45 m jalonné d'obstacles gonflables (*bunkers*). Les échanges de tirs dépassent 10,5 billes/seconde par joueur et un round peut basculer en quelques secondes.

**Problématique actuelle du streaming Paintball :**
- La vitesse du jeu rend le suivi manuel très difficile pour un réalisateur solo.
- Les spectateurs peinent à savoir combien de joueurs restent en vie sur le terrain (*Fog of War*).
- Les actions décisives ont lieu simultanément sur des flancs opposés (*Snake* vs *Doritos*).

**Vision CastoStudio :**
Fournir un module IA temps réel capable de :
1. **Réaliser le direct automatiquement (*Director AI*)** : Commuter intelligemment entre la vue large et les caméras de flancs (*Snake*, *Doritos*, *Buzzer*) selon l'intensité des duels.
2. **Générer un HUD de télémétrie en direct (*Broadcast Overlay*)** : Compteur de joueurs vivants par équipe en temps réel (ex: `5 vs 4`), alertes d'élimination, chronomètre de round et confirmation de buzzer (*Flag Hang*).

---

### 1.2 Règles Officielles du Sport & Modèle Métier
- **Format standard :** 5v5 (Xball / Speedball).
- **Objectif d'un round :** Éliminer tous les joueurs adverses OU appuyer sur le buzzer de la base adverse (*Flag Hang / Buzzer*).
- **Élimination (*Hit*) :** Tout impact de bille laissant une trace de peinture (taille d'une pièce de monnaie) sur le corps, le masque ou le marqueur élimine le joueur.
- **Protocole du joueur éliminé :** Le joueur lève immédiatement son bras ou son marqueur en l'air (*Arm Up*) et sprinte vers la *Deadbox* (zone des éliminés hors terrain).
- **Topologie du terrain :**
  - **Flanc Snake (S1 à S5) :** Bunkers bas au sol, réservés aux attaquants rapides. Zone des duels les plus spectaculaires.
  - **Flanc Dorito (D1 à D3) :** Bunkers pyramidaux triangulaires hauts. Duels à longue distance.
  - **Bunker Central (*Brick / A / X*) :** Zone tampon centrale.
  - **Bases (*Breakout Walls / Buzzers*) :** Point de départ et de validation des points.

---

## 2. 🏗️ TRD (Technical Requirements Document)

### 2.1 Architecture du Pipeline de Vision

```
[Flux Caméras RTMP / RTSP / NDI]
       │
       ├── Cam 1 : Vue Haute Large (Overhead / Tactical Wide)
       ├── Cam 2 : Flanc Snake (Ground Level)
       ├── Cam 3 : Flanc Doritos (Ground Level)
       └── Cam 4 : Base / Buzzer (Optionnel)
       │
       ▼
┌────────────────────────────────────────────────────────┐
│             Pipeline Vision IA Paintball               │
│                                                        │
│  1. Détection & Tracking des Joueurs                   │
│     • YOLOv8 Nano (person class, conf > 0.35)          │
│     • Multi-Object Tracker (ByteTrack / BoT-SORT)      │
│                                                        │
│  2. Classification d'Équipe & Rôles                    │
│     • Extraction ROI Torse/Maillot                     │
│     • Clustering Couleur HSV/k-means (Équipe A vs B)   │
│                                                        │
│  3. Détection d'Événements Sportifs                    │
│     • Détection "Arm-Up / Eliminated" (Pose keypoints) │
│     • Détection Entrée Deadbox                         │
│     • Détection Franchissement médiane Snake           │
│                                                        │
│  4. Moteur de Réalisation (State Machine)              │
│     • Calcul de densité d'action par zone              │
│     • Priorité aux duels actifs et au Snake            │
│     • Anti-Ping-Pong & Durée minimale de plan (hold)   │
└────────────────────────────────────────────────────────┘
       │
       ├───► SceneDecision (Switch gRPC vers Castor Studio)
       └───► TelemetryMetadata (JSON Roster 5v5, Éliminations, HUD)
```

### 2.2 Stratégie Modèle IA & Dataset
1. **Phase 1 (Immédiate, sans entraînement lourd) :**
   - **Détection des joueurs :** Utilisation de `yolov8n.pt` (classe `person`, classe ID 0). Les silhouettes de joueurs de paintball casqués et vêtus de maillots sont parfaitement détectées par le modèle COCO standard.
   - **Classification d'équipe :** Algorithme de clustering de couleur moyen sur le bounding box supérieur (torse/maillot).
   - **Éliminations :** Tracking spatio-temporel de vitesse + direction vers la deadbox + détection de bras levé.
2. **Phase 2 (Fine-tuning & Dataset Custom) :**
   - Entraînement d'un modèle YOLOv8 custom avec classes spécialisées :
     `[player_active, player_eliminated_arm_up, referee, paintball_marker, bunker]`.

---

## 3. 🎨 App Flow & UI/UX Design

### 3.1 Overlay Broadcast (HUD Télévision)
L'overlay est rendu en haut de l'écran ou au format broadcast standard :
```
┌─────────────────────────────────────────────────────────────────────────┐
│ [ROUGE] ● ● ● ● ○ (4)   │  ROUND 3 - 01:45  │   (3) ○ ○ ● ● ● [BLEU]    │
│ 🔥 ACTION : SNAKE BATTLE│                   │ ⚡ DERNIER KILL : BLEU #4  │
└─────────────────────────────────────────────────────────────────────────┘
```
- **Roster dynamique :** Ronds pleins (vivants) ou barrés (éliminés).
- **Bannière d'action :** Notification automatique lors d'une élimination ou d'une ruée au Snake.

### 3.2 Matrice de Réalisation Automatique (*Director Rules*)
| Événement Détecté | Choix Caméra | Durée de maintien |
| :--- | :--- | :--- |
| **Breakout (0 à 5s du round)** | `s1_wide` (Plan large d'ensemble) | 5.0 s |
| **Joueur agressif dans le Snake (S2+)** | `s2_snake` (Gros plan / Flanc Snake) | 3.5 s |
| **Duel actif sur Doritos** | `s3_doritos` (Flanc Doritos) | 3.0 s |
| **Échange simultané sur les 2 flancs** | `s1_wide` (Plan large stabilisateur) | 2.5 s |
| **Joueur touchant la base adverse / Buzzer**| `s4_buzzer` ou `s1_wide` | 4.0 s |

---

## 4. 📐 Architecture Logicielle & Backend Schema

### 4.1 Structure du Package
```
packages/paintball/
├── pyproject.toml
├── src/
│   └── castostudio_ai_paintball/
│       ├── __init__.py        # PaintballModule (AiModule gRPC)
│       ├── tracker.py         # PlayerTracker & TeamClassifier
│       ├── detector.py        # PaintballYoloDetector
│       ├── rules.py           # PaintballGameEngine (Roster 5v5, Score, Hits)
│       └── director.py        # PaintballDirectorStateMachine
```

---

## 5. 🧪 Méthodologie de Test : TDD, DDT & SDD

1. **TDD (Test-Driven Development) :**
   - `test_paintball_tracker.py` : Tests unitaires sur le tracking, la persistance des IDs et la classification de couleur d'équipe.
   - `test_paintball_game_rules.py` : Décrémentation du compteur de joueurs, validation du point au buzzer.
2. **DDT (Data-Driven Testing) :**
   - `test_paintball_ddt.py` : Matrice de scénarios multi-joueurs (5v5, 5v4, 4v4, 3v1, 1v1, 0v1) et gestion des faux-positifs arbitres.
3. **SDD (Scenario-Driven Development) :**
   - `test_paintball_sdd.py` : Simulation complète d'un round de 90 secondes avec Breakout, duels Snake, élimination en cascade et buzzer final.
