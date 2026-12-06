/*
 * Copyright (C) 2019-2024 Samuel Audet
 *
 * Licensed either under the Apache License, Version 2.0, or (at your option)
 * under the terms of the GNU General Public License as published by
 * the Free Software Foundation (subject to the "Classpath" exception),
 * either version 2, or any later version (collectively, the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *     http://www.gnu.org/licenses/
 *     http://www.gnu.org/software/classpath/license.html
 *
 * or as provided in the LICENSE.txt file that accompanied this code.
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

package org.bytedeco.cpython.helper;

import java.io.File;
import java.io.IOException;
import java.util.Arrays;
import org.bytedeco.javacpp.*;
import org.bytedeco.javacpp.annotation.*;
import org.bytedeco.cpython.*;
import static org.bytedeco.cpython.global.python.*;

public class python extends org.bytedeco.cpython.presets.python {

    /** Effectively returns {@code PyStatus_Exception(Py_InitializeFromConfig(config)) == 0}
     *  after setting the {@code home} and {@code pythonpath_env} values, for convenience. */
    public static boolean Py_Initialize(File... path) throws IOException {
        String[] strings = new String[path.length];
        for (int i = 0; i < path.length; i++) {
            strings[i] = path[i].getCanonicalPath();
        }
        return Py_Initialize(strings);
    }

    /** Effectively returns {@code PyStatus_Exception(Py_InitializeFromConfig(config)) == 0}
     *  after setting the {@code home} and {@code pythonpath_env} values, for convenience. */
    public static boolean Py_Initialize(String... path) throws IOException {
        PyConfig config = new PyConfig();
        PyConfig_InitPythonConfig(config);
        PointerPointer home = new PointerPointer(config.getPointer(BytePointer.class, config.offsetof("home")));
        Pointer p = Py_DecodeLocale(cachePackage().getCanonicalPath(), null);
        PyStatus status = PyConfig_SetString(config, home, p);
        PyMem_RawFree(p);
        if (PyStatus_Exception(status) != 0) {
            Py_ExitStatusException(status);
            return false;
        }

        PointerPointer pythonpath_env = new PointerPointer(config.getPointer(BytePointer.class, config.offsetof("pythonpath_env")));
        String separator = "";
        String string = "";
        for (String s : path) {
            string += separator + s;
            separator = File.pathSeparator;
        }
        p = Py_DecodeLocale(string, null);
        status = PyConfig_SetString(config, pythonpath_env, p);
        PyMem_RawFree(p);
        if (PyStatus_Exception(status) != 0) {
            Py_ExitStatusException(status);
            return false;
        }

        status = Py_InitializeFromConfig(config);
        if (PyStatus_Exception(status) != 0) {
            Py_ExitStatusException(status);
            return false;
        }
       return true;
    }

    /**
     * A {@link PyObject} that owns a strong reference and releases it on {@link #close()},
     * for use with try-with-resources. Since the C API returns plain pointers to objects
     * whose deallocation is controlled by reference counting, closing a regular
     * {@link PyObject} does not decrement its reference count. Wrap new references
     * returned by functions such as {@code PyObject_GetAttrString()} or
     * {@code PyObject_CallObject()} with {@link #of(PyObject)} to have them released:
     * <pre>{@code
     * try (PyRef result = PyRef.of(PyObject_CallObject(callable, args))) {
     *     // use result
     * }
     * }</pre>
     * Do not wrap borrowed references, such as those returned by {@code PyDict_GetItemString()},
     * unless {@code Py_IncRef()} has been called on them first.
     */
    @Opaque @Name("PyObject")
    public static class PyRef extends PyObject {
        /** Takes ownership of the strong reference held by {@code owned}, which may be null. */
        public PyRef(Pointer owned) { super(owned); }

        /** Returns {@code new PyRef(owned)}, taking ownership of the strong reference. */
        public static PyRef of(PyObject owned) {
            return new PyRef(owned);
        }

        /** Returns {@code this} as a plain {@link PyObject}, for convenience. */
        public PyObject get() {
            return this;
        }

        /** Returns {@code Py_REFCNT(this)}, or -1 if this reference is null or has been closed. */
        public long refCount() {
            return isNull() ? -1 : Py_REFCNT(this);
        }

        /**
         * Calls {@code Py_DecRef(this)} while holding the GIL, and then sets this pointer to null.
         * Does nothing if this reference is already null, so it is safe to call more than once.
         * The interpreter must still be initialized when this method gets called.
         */
        @Override public void close() {
            if (isNull()) {
                return;
            }
            int state = PyGILState_Ensure();
            try {
                Py_DecRef(this);
            } finally {
                PyGILState_Release(state);
                setNull();
            }
        }
    }
}
