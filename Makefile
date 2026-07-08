.PHONY: install train run test clean

install:
	pip install -r requirements.txt

train:
	python scripts/run_training.py

run:
	streamlit run src/app/app.py

test:
	pytest -q

clean:
	python -c "import shutil,glob; [shutil.rmtree(p,ignore_errors=True) for p in ['.pytest_cache','__pycache__'] if glob.glob(p)]; print('cleaned')"
