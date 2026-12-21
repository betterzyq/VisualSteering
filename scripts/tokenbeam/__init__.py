"""Matched beam evaluation of per-position activation steering."""
from tokenbench import load,save,stamp,digest,require,paths,source,MODEL
ARMS = ('base','revis','revis31','hullu','sphere','tilt','direct')
PROMPT = "Please describe this image in detail."
AUX = ('no_context','no_boost','no_penalty','shift_image')
