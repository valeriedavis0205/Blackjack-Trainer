# Blackjack-Trainer
A Yolo Model trained on playing cards used to learn blackjack basic strategy.

# How to Set Up
To use, First install "Blackjack-Trainer.zip" and unzip it where you are comfortable.

Then, in an anaconda prompt, type this code "conda create --name yolo-env1 python=3.12". This creates the environment we will use to run the model and only needs to be run once.

Next, The code we will use to run the model is as follows:

"conda activate yolo-env1

cd C:\YourPath\Blackjack-Trainer

python yolo_blackjack.py --model my_model.pt --source usb0 --resolution 1280x720"

Be sure to replace "YourPath" With the path to where the Blackjack-Trainer folder is saved on your computer

This code will run the model on a live webcam

To use this model in other situations not specific to a live webcam, visit https://github.com/EdjeElectronics/Train-and-Deploy-YOLO-Models/tree/main for more information in the "Deploy Yolo Models" section.

# How to Use

Angle the camera downwards toward a table with cards laid out as they would be during a game of blackjack. When ready, press the spacebar, and the model will say what it detects as well as the best play to make given the circumstances.
