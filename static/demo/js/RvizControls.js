( function () {

	// RViz-style OrbitViewController for THREE r128 (self-contained, no external deps).
	// Semantics mirror rviz's default orbit camera:
	//   - a FIXED scene "up" axis (controls.up); left-drag orbits around it
	//     (azimuth unbounded, elevation clamped near +/-89 deg so the view never flips).
	//   - wheel dollies (zoom) toward/away from the focal point (target).
	//   - middle-drag OR shift+left-drag OR right-drag pans the focal point.
	// Interface matches the subset of THREE.OrbitControls this demo uses
	// (.target, .update(), .handleResize(), .reset(), .dispose()) plus a small
	// testable API (.getAzimuthalAngle/.getPolarAngle/.getDistance, .rotateLeft/.rotateUp).

	const _changeEvent = { type: 'change' };
	const _startEvent = { type: 'start' };
	const _endEvent = { type: 'end' };
	const _EPS = 0.000001;
	const STATE = { NONE: -1, ROTATE: 0, DOLLY: 1, PAN: 2 };

	class RvizControls extends THREE.EventDispatcher {

		constructor( object, domElement ) {

			super();
			if ( domElement === undefined ) console.warn( 'RvizControls: domElement is now mandatory.' );

			const scope = this;
			this.object = object;
			this.domElement = domElement;
			this.domElement.style.touchAction = 'none';

			// API
			this.enabled = true;
			this.target = new THREE.Vector3();
			// fixed orbit axis (scene up); set per-scene by the app. Independent of object.up roll.
			this.up = new THREE.Vector3( 0, 1, 0 );
			this.minDistance = 0;
			this.maxDistance = Infinity;
			// elevation clamp: polar angle from up axis. rviz keeps the view from flipping over the poles.
			this.minPolarAngle = THREE.MathUtils.degToRad( 1 );    // ~ +89 deg elevation
			this.maxPolarAngle = THREE.MathUtils.degToRad( 179 );  // ~ -89 deg elevation
			this.rotateSpeed = 1.0;
			this.zoomSpeed = 1.0;
			this.panSpeed = 1.0;
			this.enableDamping = true;
			this.dampingFactor = 0.12;
			this.screen = { width: 0, height: 0 };

			this.target0 = this.target.clone();
			this.position0 = this.object.position.clone();
			this.zoom0 = this.object.zoom;

			// internals
			const spherical = new THREE.Spherical();
			const sphericalDelta = new THREE.Spherical();
			let scale = 1;
			const panOffset = new THREE.Vector3();
			const lastPosition = new THREE.Vector3();
			const lastQuaternion = new THREE.Quaternion();

			const rotateStart = new THREE.Vector2();
			const rotateEnd = new THREE.Vector2();
			const rotateDelta = new THREE.Vector2();
			const panStart = new THREE.Vector2();
			const panEnd = new THREE.Vector2();
			const panDelta = new THREE.Vector2();
			const dollyStart = new THREE.Vector2();
			const dollyEnd = new THREE.Vector2();
			const dollyDelta = new THREE.Vector2();
			let _state = STATE.NONE;

			// ---- testable rotation/dolly primitives (also used by pointer handlers) ----
			this.rotateLeft = function ( angle ) { sphericalDelta.theta -= angle; };
			this.rotateUp = function ( angle ) { sphericalDelta.phi -= angle; };
			this.dollyIn = function ( f ) { scale *= f; };   // f<1 => smaller radius => closer
			this.dollyOut = function ( f ) { scale /= f; };  // f<1 => larger radius => farther

			const panLeft = ( function () {
				const v = new THREE.Vector3();
				return function panLeft( distance, objectMatrix ) {
					v.setFromMatrixColumn( objectMatrix, 0 ); // x column of camera
					v.multiplyScalar( - distance );
					panOffset.add( v );
				};
			} )();

			const panUp = ( function () {
				const v = new THREE.Vector3();
				return function panUp( distance, objectMatrix ) {
					v.setFromMatrixColumn( objectMatrix, 1 ); // y column of camera
					v.multiplyScalar( distance );
					panOffset.add( v );
				};
			} )();

			this.pan = ( function () {
				const offset = new THREE.Vector3();
				return function pan( deltaX, deltaY ) {
					const el = scope.domElement;
					const position = scope.object.position;
					offset.copy( position ).sub( scope.target );
					let targetDistance = offset.length();
					// half of the fov is center to top of screen (perspective)
					targetDistance *= Math.tan( ( scope.object.fov / 2 ) * Math.PI / 180.0 );
					panLeft( 2 * deltaX * targetDistance / scope.screen.height, scope.object.matrix );
					panUp( 2 * deltaY * targetDistance / scope.screen.height, scope.object.matrix );
				};
			} )();

			// ---- update: apply accumulated deltas in a y-up working frame, then map back ----
			this.update = ( function () {
				const offset = new THREE.Vector3();
				const quat = new THREE.Quaternion();
				const quatInverse = new THREE.Quaternion();

				return function update() {
					// quaternion that rotates the (arbitrary) scene up axis onto +Y
					quat.setFromUnitVectors( scope.up, new THREE.Vector3( 0, 1, 0 ) );
					quatInverse.copy( quat ).invert();

					const position = scope.object.position;
					offset.copy( position ).sub( scope.target );
					offset.applyQuaternion( quat );
					spherical.setFromVector3( offset );

					if ( scope.enableDamping ) {
						spherical.theta += sphericalDelta.theta * scope.dampingFactor;
						spherical.phi += sphericalDelta.phi * scope.dampingFactor;
					} else {
						spherical.theta += sphericalDelta.theta;
						spherical.phi += sphericalDelta.phi;
					}

					// elevation clamp (no pole flip); azimuth is left unbounded
					spherical.phi = Math.max( scope.minPolarAngle, Math.min( scope.maxPolarAngle, spherical.phi ) );
					spherical.makeSafe();

					spherical.radius *= scale;
					spherical.radius = Math.max( scope.minDistance, Math.min( scope.maxDistance, spherical.radius ) );

					// pan the focal point
					scope.target.add( panOffset );

					offset.setFromSpherical( spherical );
					offset.applyQuaternion( quatInverse );
					position.copy( scope.target ).add( offset );

					scope.object.up.copy( scope.up );
					scope.object.lookAt( scope.target );

					if ( scope.enableDamping ) {
						sphericalDelta.theta *= ( 1 - scope.dampingFactor );
						sphericalDelta.phi *= ( 1 - scope.dampingFactor );
						panOffset.multiplyScalar( 1 - scope.dampingFactor );
					} else {
						sphericalDelta.set( 0, 0, 0 );
						panOffset.set( 0, 0, 0 );
					}
					scale = 1;

					if ( lastPosition.distanceToSquared( scope.object.position ) > _EPS ||
						 8 * ( 1 - lastQuaternion.dot( scope.object.quaternion ) ) > _EPS ) {
						scope.dispatchEvent( _changeEvent );
						lastPosition.copy( scope.object.position );
						lastQuaternion.copy( scope.object.quaternion );
						return true;
					}
					return false;
				};
			} )();

			this.getAzimuthalAngle = function () { return spherical.theta; };
			this.getPolarAngle = function () { return spherical.phi; };
			this.getDistance = function () { return scope.object.position.distanceTo( scope.target ); };

			this.handleResize = function () {
				const box = scope.domElement.getBoundingClientRect();
				scope.screen.width = box.width;
				scope.screen.height = box.height;
			};

			this.reset = function () {
				scope.target.copy( scope.target0 );
				scope.object.position.copy( scope.position0 );
				scope.object.zoom = scope.zoom0;
				scope.object.updateProjectionMatrix();
				sphericalDelta.set( 0, 0, 0 ); panOffset.set( 0, 0, 0 ); scale = 1;
				scope.update();
				scope.dispatchEvent( _changeEvent );
			};

			// ---- pointer handling ----
			function wantsPan( event ) {
				// middle button, right button, or shift+left  => pan (rviz focal-point move)
				return event.button === 1 || event.button === 2 || ( event.button === 0 && event.shiftKey );
			}

			function onPointerDown( event ) {
				if ( scope.enabled === false ) return;
				if ( wantsPan( event ) ) {
					_state = STATE.PAN;
					panStart.set( event.clientX, event.clientY );
				} else if ( event.button === 0 ) {
					_state = STATE.ROTATE;
					rotateStart.set( event.clientX, event.clientY );
				} else {
					_state = STATE.NONE;
					return;
				}
				scope.domElement.ownerDocument.addEventListener( 'pointermove', onPointerMove );
				scope.domElement.ownerDocument.addEventListener( 'pointerup', onPointerUp );
				scope.dispatchEvent( _startEvent );
			}

			function onPointerMove( event ) {
				if ( scope.enabled === false ) return;
				if ( _state === STATE.ROTATE ) {
					rotateEnd.set( event.clientX, event.clientY );
					rotateDelta.subVectors( rotateEnd, rotateStart ).multiplyScalar( scope.rotateSpeed );
					const h = scope.screen.height || 1;
					scope.rotateLeft( 2 * Math.PI * rotateDelta.x / h ); // azimuth: unbounded
					scope.rotateUp( 2 * Math.PI * rotateDelta.y / h );   // elevation: clamped in update()
					rotateStart.copy( rotateEnd );
				} else if ( _state === STATE.PAN ) {
					panEnd.set( event.clientX, event.clientY );
					panDelta.subVectors( panEnd, panStart ).multiplyScalar( scope.panSpeed );
					scope.pan( panDelta.x, panDelta.y );
					panStart.copy( panEnd );
				}
			}

			function onPointerUp() {
				scope.domElement.ownerDocument.removeEventListener( 'pointermove', onPointerMove );
				scope.domElement.ownerDocument.removeEventListener( 'pointerup', onPointerUp );
				_state = STATE.NONE;
				scope.dispatchEvent( _endEvent );
			}

			function onMouseWheel( event ) {
				if ( scope.enabled === false ) return;
				event.preventDefault();
				const f = Math.pow( 0.95, scope.zoomSpeed );
				if ( event.deltaY < 0 ) scope.dollyIn( f ); else if ( event.deltaY > 0 ) scope.dollyOut( f );
				scope.dispatchEvent( _startEvent );
				scope.dispatchEvent( _endEvent );
			}

			function contextmenu( event ) { if ( scope.enabled ) event.preventDefault(); }

			this.dispose = function () {
				scope.domElement.removeEventListener( 'contextmenu', contextmenu );
				scope.domElement.removeEventListener( 'pointerdown', onPointerDown );
				scope.domElement.removeEventListener( 'wheel', onMouseWheel );
				scope.domElement.ownerDocument.removeEventListener( 'pointermove', onPointerMove );
				scope.domElement.ownerDocument.removeEventListener( 'pointerup', onPointerUp );
			};

			this.domElement.addEventListener( 'contextmenu', contextmenu );
			this.domElement.addEventListener( 'pointerdown', onPointerDown );
			this.domElement.addEventListener( 'wheel', onMouseWheel, { passive: false } );

			this.handleResize();
			this.update();
		}

	}

	THREE.RvizControls = RvizControls;

} )();
