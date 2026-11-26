# SOFTLY-care
Who Gets Care Today? is an interactive research project guided by Prof. Rahul Meshram at IIT Madras. It explores Reinforcement Learning and Restless Multi-Armed Bandits to show how hospitals can allocate limited treatments across patients over time, considering changing health and future needs to make care priorities clearer and easier to discuss.

# How to use the website

Open the website link, or double-click rmab.html from the zip.
In Set up the clinic, choose the number of patients, doctors per day, days, treatments per patient and seed. You can skip this and keep the defaults. If you change a slider, press Apply and reset.
Scroll to Allocate care, day by day. Day 1's allocation is already calculated, and you can press Run allocation to solve it again.
Read the result. The doctor boxes show who is assigned, and the patient cards show each patient's SPI and the reason for the decision.
Press Apply and next day. The selected patients are treated, everyone's health changes at random, and the next day's allocation appears automatically.
Repeat step 5 until "Simulation complete" appears. You can press Auto-play instead to run the days automatically, and press it again to pause.
Scroll to Results to see total reward, gain compared with no treatment, and the charts.

# the code,which is developed me, drawing the core intuition from research papers on Reinforcement Learning and Restless Multi-Armed Bandits.
