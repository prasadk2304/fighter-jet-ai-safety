# Flight Envelope Protection System using LSTM Neural Networks

## Project Overview

Modern fighter jets operate on the razor's edge of physics, where high-performance maneuvers in air shows and tactical sorties leave little margin for error. A momentary lapse in energy management or a deep stall at low altitude can lead to catastrophic loss of control, as seen in tragic incidents like the LCA Tejas crash. This project implements a Predictive Flight Safety System using Deep Learning to address these risks. By training a Long Short-Term Memory (LSTM) network on synthetic flight data, the system acts as a digital co-pilot that understands the physics of flight rather than just reacting to simple threshold violations. The system monitors the aircraft's 6-Degree-of-Freedom (6-DOF) state in real-time, predicting "Flight Envelope Excursions"—dangerous states like stalls, spins, or ground collisions—seconds before they become unrecoverable, potentially triggering an automated recovery (Auto-GCAS).

## The Problem with Traditional Safety Systems

Traditional safety systems, such as standard Ground Proximity Warning Systems (GPWS), are often reactive and rely heavily on simple static thresholds. For example, a rule might trigger an alarm only if the altitude drops below 200 meters. However, this logic fails in high-energy maneuvering contexts typical of fighter aircraft. A jet diving at Mach 1.0 requires significantly more than 200 meters to pull up due to inertia and turn radius. Furthermore, a jet can be at a "safe" altitude of 2,000 meters but in a critically dangerous state if its airspeed is near zero (a deep stall). A simple altitude sensor would see this scenario as safe, while the physics dictates an imminent crash. The objective of this project was to build an AI that understands these complex, non-linear trends and energy states.

## Methodology: From Simulation to Prediction

### Synthetic Data Generation

Since real black-box flight data from military jets is classified or proprietary, the first step involved building a custom 6-DOF Physics Simulator in Python. This simulator models a generic 12,000kg fighter jet, calculating Lift, Drag, Thrust, and Gravity vectors at every time step. Key dynamics modeled included stall behavior, where the lift coefficient drops drastically if the Angle of Attack (AOA) exceeds 18 degrees, and atmospheric density effects on engine performance. The simulator generated over 6,000 time-series data points covering a wide range of scenarios: safe maneuvers like loops and steady patrols; edge cases involving high-G turns and fuel starvation; and crash scenarios such as "suicide dives" and unrecoverable spins.

### The AI Model Architecture

The core of the system is a Long Short-Term Memory (LSTM) neural network. LSTMs were chosen because flight data is inherently temporal; the safety of a current state depends heavily on the trajectory of the previous few seconds. The model takes a "sliding window" input of the last 10 data points (representing 1 second of flight history) to predict the future safety state. The architecture consists of an LSTM layer with 64 units to capture complex time dependencies, followed by a Dropout layer (0.2) to prevent overfitting to simulator quirks. A final Dense layer with Softmax activation outputs probabilities for three distinct classes: Safe, Warning, and Danger. Class weights were applied during training to force the model to prioritize rare "Danger" events over the abundant "Safe" flight data.

### Validation and Stress Testing

The model was rigorously tested on "unseen data"—hand-scripted scenarios that were not part of the training set. In the "Suicide Dive" test case, where a pilot dives from 800m straight into the ground, the AI successfully predicted "Danger" at 500m, providing a critical 4-second safety margin for an Auto-GCAS to intervene. In the "Failed Loop" test case, the jet attempted a loop with insufficient speed, running out of energy at the top (1,000m) and falling backward. While traditional sensors would read "High Altitude = Safe," the AI correctly interpreted the "Zero Airspeed + High AOA" signature as a fatal danger while the jet was still climbing.

## Results and Performance Analysis

The system achieved a 100% recall rate for "Danger" events in the test set, meaning it never missed a crash scenario. It also maintained a false alarm rate of less than 1%, remaining silent during aggressive but safe aerobatics. A visual analysis of the "True Safe Patrol" test case demonstrated the system's predictive power: when the pilot cut the throttle at 1,000m, the AI confidence remained 100% "Safe" for the first 15 seconds of steady flight. However, just 3 seconds after the throttle cut—long before the aircraft entered a steep dive—the AI detected the subtle loss of airspeed and vertical speed trends, flipping the confidence to 100% "Danger." This provided ample warning time to restart engines or eject, preventing the simulated crash that occurred 15 seconds later.

## Conclusion and Future Scope

This project demonstrates that Deep Learning can effectively enhance flight safety systems by learning the complex, non-linear relationships between airspeed, angle of attack, and control inputs. The AI acts as a proactive guardian, capable of interpreting energy states that simple sensors miss. Future enhancements for this project could include deploying the model on embedded hardware (like a Raspberry Pi or Jetson Nano) to process real-time data from flight simulators like FlightGear. Additionally, Explainable AI (XAI) techniques like SHAP values could be integrated to display *why* the AI triggered an alarm (e.g., "Pull Up! Reason: Low Energy"). Finally, the system could evolve from a warning system into an active control agent using Reinforcement Learning to execute recovery maneuvers autonomously.
