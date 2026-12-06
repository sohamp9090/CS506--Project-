.PHONY: install collect process visualize train all test

install:
	pip install -r requirements.txt
	pip install pytest

collect:
	python src/collect.py

process:
	python src/process.py

visualize:
	python src/visualize.py

train:
	python src/train.py

all: process visualize train

test:
	pytest -v