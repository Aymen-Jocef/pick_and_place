# ROS 2 adds itself to PYTHONPATH and breaks pytest in the venv, so it is cleared here.
export PYTHONPATH :=
export OMP_NUM_THREADS := 1
export OPENBLAS_NUM_THREADS := 1
export MUJOCO_GL ?= egl
VENV ?= $(HOME)/venvs/x2pp
PY := $(VENV)/bin/python
POLICY ?= checkpoints/final.onnx

.PHONY: view setup third_party model test demos train eval ablation video video-poses ros

setup:                      ## venv, packages and MuJoCo checks
	test -x $(PY) || (curl -sSLo /tmp/virtualenv.pyz https://bootstrap.pypa.io/virtualenv.pyz && python3 /tmp/virtualenv.pyz $(VENV))
	$(VENV)/bin/pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
	$(PY) -c "import mujoco; print('mujoco', mujoco.__version__)"
	$(PY) -c "import mujoco; m=mujoco.MjModel.from_xml_path('assets/robot/scene.xml'); d=mujoco.MjData(m); mujoco.mj_forward(m,d); r=mujoco.Renderer(m); r.update_scene(d); print('render', r.render().shape); r.close()"

third_party:                ## only needed to rebuild the model from the URDFs
	test -d third_party/agibot_x2_urdf || git clone https://github.com/AgibotTech/agibot_x2_urdf third_party/agibot_x2_urdf
	git -C third_party/agibot_x2_urdf checkout -q $$(awk '/agibot_x2_urdf/{print $$2}' third_party/COMMITS.txt)

model: third_party          ## rebuild assets/robot and run gate 1
	$(PY) -W ignore -m x2pp.model.build_hybrid
	$(PY) scripts/check_model.py --render

test:
	$(PY) -m pytest -q tests

demos:                      ## about 8 minutes
	$(PY) -m x2pp.data.collect --out data/demos.npz --episodes 1500

train:                      ## all training runs of the report
	bash scripts/train_all.sh

eval:                       ## 100 unseen episodes per object
	$(PY) -m x2pp.eval.evaluate --policy $(POLICY) -n 100 --out results/final.json

view:                       ## live window, close it to stop
	env -u MUJOCO_GL $(PY) scripts/view.py $(ARGS)

video:
	$(PY) scripts/make_video.py

video-poses:                ## successes and failures from different start poses
	$(PY) scripts/poses_video.py

ros:                        ## policy node against the simulated robot
	bash scripts/run_ros_test.sh
